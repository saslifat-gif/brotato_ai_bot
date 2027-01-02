//! Offline 24 Hz action loop. Spatial units are native map units, clocks are seconds.
use std::f64::consts::{FRAC_1_SQRT_2 as K, TAU};
use std::ops::{Add, Mul, Sub};
pub mod hall;
#[cfg(test)]
mod tests;
pub const PARAMS: usize = 25;
pub const EVENT: usize = 13;
pub const GUN: usize = 5;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct V(f64, f64);
impl Add for V {
    type Output = V;
    fn add(self, b: V) -> V {
        V(self.0 + b.0, self.1 + b.1)
    }
}
impl Sub for V {
    type Output = V;
    fn sub(self, b: V) -> V {
        V(self.0 - b.0, self.1 - b.1)
    }
}
impl Mul<f64> for V {
    type Output = V;
    fn mul(self, s: f64) -> V {
        V(self.0 * s, self.1 * s)
    }
}
impl V {
    fn dot(self, b: V) -> f64 {
        self.0 * b.0 + self.1 * b.1
    }
    fn len2(self) -> f64 {
        self.dot(self)
    }
    fn unit(self) -> V {
        self * (1. / self.len2().sqrt().max(1e-10))
    }
}
const DIR: [V; 9] = [
    V(0., 0.),
    V(0., -1.),
    V(0., 1.),
    V(-1., 0.),
    V(1., 0.),
    V(-K, -K),
    V(K, -K),
    V(-K, K),
    V(K, K),
];
// Earliest point of contact on the relative segment; handle stationary overlap.
fn sweep(p: V, d: V, r: f64) -> Option<f64> {
    let c = p.len2() - r * r;
    if c <= 0. {
        return Some(0.);
    }
    let b = p.dot(d);
    let a = d.len2();
    let disc = b * b - a * c;
    if b >= 0. || disc < 0. || a <= 1e-12 {
        return None;
    }
    let t = (-b - disc.sqrt()) / a;
    (t <= 1.).then_some(t)
}
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / 9007199254740992.
    }
}
#[derive(Clone, Copy)]
struct Gun {
    damage: f64,
    range: f64,
    period: f64,
    crit: f64,
    mult: f64,
    next: f64,
}
#[derive(Clone, Copy)]
struct Bullet {
    p: V,
    v: V,
    r: f64,
    damage: f64,
    ttl: f64,
    struck: [usize; 8],
    used: usize,
}
#[derive(Clone, Copy)]
struct Loot {
    p: V,
    value: f64,
}
const PURSUER: u8 = 1;
const BUFFER: u8 = 2;
const CHARGER: u8 = 3;
const SHOOTER: u8 = 4;
const MAJOR: u8 = 5;
const FIXED: u8 = 6;
#[derive(Clone)]
struct Mob {
    id: usize,
    slow: f64,
    p: V,
    old: V,
    v: V,
    hp: f64,
    r: f64,
    damage: f64,
    walk: f64,
    kind: u8,
    boss: bool,
    boosted: bool,
    boost_hp: f64,
    boost_damage: f64,
    born: f64,
    next: f64,
    shot: f64,
    rush: f64,
    range: f64,
    launch: f64,
    heading: V,
}
impl Mob {
    fn from_event(row: [f64; EVENT], p: V, t: f64, delay: f64) -> Self {
        let [_, _, hp, damage, r, walk, kind, boss, shot, rush, range, boost_hp, boost_damage] =
            row;
        Self {
            p,
            old: p,
            id: 0,
            slow: 0.,
            v: V::default(),
            hp,
            r,
            damage,
            walk,
            kind: kind as u8,
            boss: boss != 0.,
            boosted: false,
            boost_hp,
            boost_damage,
            born: t,
            next: t + if kind as u8 == BUFFER { 0.35 } else { delay },
            shot,
            rush,
            range,
            launch: -1.,
            heading: V::default(),
        }
    }
    fn speed(&self, t: f64) -> f64 {
        if self.kind == PURSUER {
            self.walk + 45. * (t - self.born + 1e-9).floor().clamp(0., 10.)
        } else {
            self.walk
        }
    }
    fn buff(&mut self) -> bool {
        if self.hp <= 0.
            || self.boosted
            || self.boost_hp <= 0.
            || self.kind == MAJOR
            || self.kind == BUFFER
        {
            return false;
        }
        self.boosted = true;
        self.hp = self.boost_hp;
        self.damage = self.boost_damage;
        self.walk *= 1.5;
        true
    }
    fn move_to(&mut self, player: V, t: f64, h: f64, size: V) {
        self.old = self.p;
        let d = player - self.p;
        let r = d.len2().sqrt();
        let dir = d.unit();
        let rate = match self.kind {
            BUFFER => {
                if r < 500. {
                    -self.walk
                } else if r > 540. {
                    self.walk
                } else {
                    0.
                }
            }
            FIXED => 0.,
            SHOOTER => {
                if r < 260. {
                    -self.walk
                } else if r > 470. {
                    self.walk
                } else {
                    0.
                }
            }
            _ => self.speed(t),
        };
        self.v = dir * (rate * (1. - self.slow));
        if self.kind == CHARGER {
            if self.launch < 0. && t >= self.next && r < self.range {
                self.launch = t + 0.42;
                self.heading = dir;
            }
            if self.launch >= 0. {
                if t < self.launch {
                    self.v = V::default()
                } else if t < self.launch + 0.74 {
                    self.v = self.heading * self.rush
                } else {
                    self.launch = -1.;
                    self.next = t + 1.3;
                }
            }
        }
        self.p = self.p + self.v * h;
        self.p.0 = self.p.0.clamp(0., size.0);
        self.p.1 = self.p.1.clamp(0., size.1);
    }
}
pub struct Arena {
    burst: f64,
    stationary: bool,
    stream: bool,
    dodge_cap: f64,
    shield: bool,
    fragile: bool,
    no_heal: bool,
    pellets: usize,
    cfg: [f64; PARAMS],
    events: Vec<[f64; EVENT]>,
    cursor: usize,
    guns: Vec<Gun>,
    enemies: Vec<Mob>,
    friendly: Vec<Bullet>,
    hostile: Vec<Bullet>,
    loot: Vec<Loot>,
    combat: Rng,
    drops: Rng,
    spawn_rng: Rng,
    size: V,
    p: V,
    v: V,
    prev: usize,
    time: f64,
    ticks: usize,
    hp: f64,
    max_hp: f64,
    immune: f64,
    leech: f64,
    regen: f64,
    cash: f64,
    bank: f64,
    level: f64,
    xp: f64,
    kills: u32,
    bosses: u32,
    targets: u32,
    damage: f64,
    income: f64,
    crates: u32,
    fired: u32,
    hits: u32,
    buffs: u32,
    status: u8,
}
impl Arena {
    // Config: width, height, seconds, wave, speed, HP, max HP, armor, dodge,
    // lifesteal, regen, pickup distance, luck, cash, bank, level, XP, XP factor,
    // bullet speed, torture HP/sec, blood donation/sec, max HP cap,
    // extra impacts, damage modifier per pierce (%), slow per impact (%).
    pub fn new(
        seed: u64,
        c: [f64; PARAMS],
        g: &[[f64; GUN]],
        plan: &[[f64; EVENT]],
    ) -> Result<Self, &'static str> {
        if !c
            .iter()
            .chain(g.iter().flatten())
            .chain(plan.iter().flatten())
            .all(|x| x.is_finite() && x.abs() <= 1e10)
            || !(100. ..=8192.).contains(&c[0])
            || !(100. ..=8192.).contains(&c[1])
            || !(1. ..=180.).contains(&c[2])
            || !(1. ..=20.).contains(&c[3])
            || c[3].fract() != 0.
            || c[15] < 0.
            || c[16] < 0.
            || c[17] < 0.
            || c[17] > 100.
            || c[19] < 0.
            || c[20] < 0.
            || !(0. ..=8.).contains(&c[22])
            || c[22].fract() != 0.
            || c[24] < 0.
            || c[4] <= 0.
            || c[5] <= 0.
            || c[5] > c[6]
            || c[18] <= 0.
            || c[21] < c[6]
            || g.len() > 24
            || g.iter().any(|q| q[0] <= 0. || q[1] <= 0. || q[2] <= 0.)
            || plan.len() > 4096
            || plan.windows(2).any(|w| w[0][0] > w[1][0])
            || plan.iter().any(|a| {
                a[0] < 0.
                    || a[0] >= c[2]
                    || a[1] < 0.
                    || a[2] <= 0.
                    || a[4] <= 0.
                    || a[5] < 0.
                    || !(0. ..=6.).contains(&a[6])
                    || a[6].fract() != 0.
                    || (a[7] != 0. && a[7] != 1.)
            })
        {
            return Err("invalid scenario");
        }
        let guns = g
            .iter()
            .enumerate()
            .map(|(i, &[damage, range, period, crit, mult])| Gun {
                damage,
                range,
                period,
                crit,
                mult,
                next: period * i as f64 / g.len() as f64,
            })
            .collect();
        let size = V(c[0], c[1]);
        Ok(Self {
            burst: 0.,
            stationary: false,
            stream: false,
            dodge_cap: 0.6,
            shield: false,
            fragile: false,
            no_heal: false,
            pellets: 1,
            cfg: c,
            events: plan.to_vec(),
            cursor: 0,
            guns,
            enemies: vec![],
            friendly: vec![],
            hostile: vec![],
            loot: vec![],
            combat: Rng(seed),
            drops: Rng(seed ^ 0xa31f),
            spawn_rng: Rng(seed ^ 0x92be),
            size,
            p: size * 0.5,
            v: V::default(),
            prev: 0,
            time: 0.,
            ticks: 0,
            hp: c[5],
            max_hp: c[6],
            immune: 0.,
            leech: 0.,
            regen: 0.,
            cash: c[13],
            bank: c[14],
            level: c[15],
            xp: c[16],
            kills: 0,
            bosses: 0,
            targets: plan.iter().filter(|a| a[7] != 0.).count() as u32,
            damage: 0.,
            income: 0.,
            crates: 0,
            fired: 0,
            hits: 0,
            buffs: 0,
            status: 0,
        })
    }
    fn spawn(&mut self) {
        while self.cursor < self.events.len() && self.events[self.cursor][0] <= self.time + 1e-9 {
            let e = self.events[self.cursor];
            self.cursor += 1;
            let mut p;
            let mut draws = 0;
            loop {
                let a = self.spawn_rng.draw() * TAU;
                p = self.p + V(a.cos(), a.sin()) * e[1];
                p.0 = p.0.clamp(16., self.size.0 - 16.);
                p.1 = p.1.clamp(16., self.size.1 - 16.);
                draws += 1;
                if (p - self.p).len2() >= 350. * 350. || draws >= 8 {
                    break;
                }
            }
            self.enemies.push(Mob::from_event(
                e,
                p,
                self.time,
                0.6 + self.spawn_rng.draw(),
            ));
            self.enemies.last_mut().unwrap().id = self.cursor;
        }
    }
    fn attacks(&mut self) {
        for i in 0..self.enemies.len() {
            let a = &self.enemies[i];
            if self.time < a.next {
                continue;
            }
            let p = a.p;
            if a.kind == BUFFER {
                let mut cast = false;
                for b in &mut self.enemies {
                    if (b.p - p).len2() <= 90000. && b.buff() {
                        self.buffs += 1;
                        cast = true
                    }
                }
                self.enemies[i].next = self.time + if cast { 4. } else { 0.25 };
            } else if a.shot > 0. {
                let major = a.kind == MAJOR;
                let theta = (self.p.1 - p.1).atan2(self.p.0 - p.0);
                for &da in if major {
                    &[-0.25, 0., 0.25][..]
                } else {
                    &[0.][..]
                } {
                    let angle = theta + da;
                    self.hostile.push(Bullet {
                        p,
                        v: V(angle.cos(), angle.sin()) * a.shot,
                        r: 17.,
                        damage: a.damage,
                        ttl: 4.,
                        struck: [0; 8],
                        used: 0,
                    });
                }
                self.enemies[i].next = self.time + if major { 1.3 } else { 2.2 };
            }
        }
    }
    fn fire(&mut self) {
        if self.stationary && self.v.len2() > 0. {
            return;
        }
        if self.enemies.is_empty() || !self.guns.iter().any(|g| self.time + 1e-9 >= g.next) {
            return;
        }
        let Some(target) = self
            .enemies
            .iter()
            .min_by(|a, b| (a.p - self.p).len2().total_cmp(&(b.p - self.p).len2()))
        else {
            return;
        };
        let to = target.p - self.p;
        for g in &mut self.guns {
            if g.next > self.time + 1e-9 || to.len2() > g.range * g.range {
                continue;
            }
            let moving = self.stream && self.v.len2() > 0.;
            let damage = g.damage
                * if moving { 1.4 } else { 1. }
                * if self.combat.draw() < g.crit {
                    g.mult
                } else {
                    1.
                };
            let aim = to.unit();
            for i in 0..self.pellets {
                let dir = if self.pellets == 1 {
                    aim
                } else {
                    let (s, c) = ((i as f64 - (self.pellets - 1) as f64 * 0.5) * 0.17).sin_cos();
                    V(aim.0 * c - aim.1 * s, aim.0 * s + aim.1 * c)
                };
                self.friendly.push(Bullet {
                    p: self.p,
                    v: dir * self.cfg[18],
                    r: 6.,
                    damage,
                    ttl: (g.range + 60.) / self.cfg[18],
                    struck: [0; 8],
                    used: 0,
                });
                self.fired += 1;
            }
            g.next = self.time + g.period / if moving { 1.4 } else { 1. };
        }
    }
    fn impact(&mut self, h: f64) {
        let mut i = 0;
        while i < self.friendly.len() {
            let b = self.friendly[i];
            let delta = b.v * h.min(b.ttl);
            let mut best = 1.01;
            let mut hit = None;
            for (j, a) in self.enemies.iter().enumerate() {
                if a.hp <= 0. || b.struck[..b.used].contains(&a.id) {
                    continue;
                }
                if let Some(t) = sweep(
                    b.p - a.old,
                    delta - (a.p - a.old) * (b.ttl / h).min(1.),
                    a.r + b.r,
                ) {
                    if t < best {
                        best = t;
                        hit = Some(j)
                    }
                }
            }
            if let Some(j) = hit {
                self.hits += 1;
                let a = &mut self.enemies[j];
                a.hp -= b.damage;
                a.slow = (a.slow + self.cfg[24] / 100.).min(0.2);
                if !self.no_heal
                    && self.cfg[19] == 0.
                    && self.time >= self.leech
                    && self.combat.draw() < self.cfg[9]
                {
                    self.hp = (self.hp + 1.).min(self.max_hp);
                    self.leech = self.time + 0.1;
                }
                if a.hp <= 0. {
                    self.kills += 1;
                    self.bosses += a.boss as u32;
                    if a.kind == MAJOR
                        || self.drops.draw()
                            < (0.002 * (1. + self.cfg[12].max(0.) / 100.)).min(0.05)
                    {
                        self.crates += 1;
                    }
                    if self.drops.draw() < (1. - 0.035 * (self.cfg[3] - 1.)).max(0.35) {
                        let bonus = self.bank.min(1.).max(0.);
                        self.bank -= bonus;
                        self.loot.push(Loot {
                            p: a.p,
                            value: 1. + bonus,
                        });
                    }
                }
                if b.used < self.cfg[22] as usize {
                    // Retry the same segment, excluding earlier targets. This also
                    // catches a second hit inside a single physics interval.
                    let q = &mut self.friendly[i];
                    q.struck[q.used] = a.id;
                    q.used += 1;
                    q.damage = (q.damage * (1. + self.cfg[23] / 100.)).max(1.);
                } else {
                    self.friendly.swap_remove(i);
                }
            } else if b.ttl <= h {
                self.friendly.swap_remove(i);
            } else {
                self.friendly[i].p = b.p + delta;
                self.friendly[i].ttl -= h;
                i += 1;
            }
        }
    }
    fn hurt(&mut self, damage: f64) {
        if self.time < self.immune || self.hp <= 0. {
            return;
        }
        self.immune = self.time + 0.375;
        if self.combat.draw() < self.cfg[8].clamp(0., self.dodge_cap) {
            return;
        }
        if std::mem::take(&mut self.shield) {
            return;
        }
        let armor = self.cfg[7];
        let loss = (damage * (1. - armor / (15. + armor.abs())) + self.combat.draw())
            .floor()
            .max(1.)
            .min(self.hp);
        let loss = if self.fragile { self.hp } else { loss };
        self.hp -= loss;
        self.damage += loss;
        if self.burst > 0. {
            for e in &mut self.enemies {
                if e.hp > 0. && (e.p - self.p).len2() < (220. + e.r).powi(2) {
                    e.hp -= self.burst;
                    if e.hp <= 0. {
                        self.kills += 1;
                        self.bosses += e.boss as u32;
                        self.loot.push(Loot { p: e.p, value: 1. });
                    }
                }
            }
        }
    }
    fn piece(&mut self, h: f64, vel: V) {
        self.spawn();
        self.attacks();
        self.fire();
        let mut next = self.p + vel * h;
        next.0 = next.0.clamp(24., self.size.0 - 24.);
        next.1 = next.1.clamp(36., self.size.1 - 12.);
        let delta = next - self.p;
        for a in &mut self.enemies {
            a.move_to(self.p - self.v * (1. / 60.), self.time, h, self.size)
        }
        // Narrow-phase pair repulsion. Contact and crowd radii differ.
        for i in 1..self.enemies.len() {
            let (prev, rest) = self.enemies.split_at_mut(i);
            let a = &mut rest[0];
            for b in prev {
                let d = a.p - b.p;
                if d.0.abs() > 44. || d.1.abs() > 44. {
                    continue;
                }
                let radius = |a: &Mob| {
                    if a.kind == PURSUER {
                        14.
                    } else if a.kind == BUFFER {
                        8.5
                    } else {
                        a.r.min(21.)
                    }
                };
                let limit = radius(a) + radius(b);
                let r2 = d.len2();
                if r2 < limit * limit && r2 > 1e-12 {
                    let r = r2.sqrt();
                    let push = d * ((limit - r).min(7.) * 0.5 * (60. * h).min(1.) / r);
                    a.p = a.p + push;
                    b.p = b.p - push;
                }
            }
        }
        self.impact(h);
        self.enemies.retain(|a| a.hp > 0.);
        for i in 0..self.enemies.len() {
            let a = &mut self.enemies[i];
            if a.hp > 0. && sweep(a.old - self.p, a.p - a.old - delta, a.r + 21.).is_some() {
                if a.kind == PURSUER {
                    a.born = self.time + h;
                }
                let amount = a.damage;
                self.hurt(amount);
            }
        }
        let mut j = 0;
        while j < self.hostile.len() {
            let b = self.hostile[j];
            if sweep(b.p - self.p, b.v * h - delta, b.r + 21.).is_some() {
                self.hurt(b.damage);
                self.hostile.swap_remove(j);
            } else if b.ttl <= h {
                self.hostile.swap_remove(j);
            } else {
                self.hostile[j].p = b.p + b.v * h;
                self.hostile[j].ttl -= h;
                j += 1;
            }
        }
        self.p = next;
        if self.burst > 0. {
            self.enemies.retain(|a| a.hp > 0.)
        }
        self.v = vel;
        let old_sec = (self.time + 1e-9).floor();
        self.time += h;
        if self.hp <= 0. {
            self.status = 1;
            return;
        }
        self.loot.retain_mut(|o| {
            let d = self.p - o.p;
            if d.len2() <= self.cfg[11].powi(2) {
                o.p = o.p + d.unit() * (950. * h);
            }
            if (self.p - o.p).len2() > 37. * 37. {
                return true;
            }
            self.cash += o.value;
            self.income += o.value;
            self.xp += o.value * self.cfg[17];
            false
        });
        while self.xp >= (self.level + 4.).powi(2) {
            self.xp -= (self.level + 4.).powi(2);
            self.level += 1.;
            self.max_hp = (self.max_hp + 1.).min(self.cfg[21]);
            self.hp = (self.hp + 1.).min(self.max_hp);
        }
        if !self.no_heal && self.cfg[19] == 0. && self.cfg[10] > 0. {
            self.regen += h * (self.cfg[10] + 1.25) / 11.25;
            self.hp = (self.hp + self.regen.floor()).min(self.max_hp);
            self.regen = self.regen.fract();
        }
        if (self.time + 1e-9).floor() > old_sec {
            if self.stream && self.v.len2() == 0. {
                let interest = (self.cash * 0.03).floor().min(25.);
                self.cash += interest;
                self.income += interest;
            }
            self.hp = (self.hp + self.cfg[19]).min(self.max_hp);
            let drain = self.cfg[20].min((self.hp - 1.).max(0.));
            self.hp -= drain;
            self.damage += drain;
        }
        if self.cfg[3] == 20. && self.targets > 0 && self.bosses == self.targets {
            self.status = 3
        } else if self.time + 1e-8 >= self.cfg[2] {
            self.status = 2
        }
        if self.status >= 2 {
            self.bank += self.loot.iter().map(|o| o.value).sum::<f64>();
        }
    }
    pub fn step(&mut self, action: usize) -> Result<u8, &'static str> {
        if action >= 9 || self.status != 0 {
            return Err("illegal action or terminal wave");
        }
        let old = DIR[self.prev] * self.cfg[4];
        let new = DIR[action] * self.cfg[4];
        // Hold previous input for 25 ms, apply current for the final physics interval.
        for (dt, v) in [(1.0_f64 / 60., old), (1. / 120., old), (1. / 60., new)] {
            self.piece(dt.min(self.cfg[2] - self.time), v);
            if self.status != 0 {
                break;
            }
        }
        self.prev = action;
        self.ticks += 1;
        Ok(self.status)
    }
}
