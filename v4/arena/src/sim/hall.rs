//! One vectorizable task for every profile. Wave and loadout scaling are training
//! approximations; no save files, live menus, future spawns or controller DLLs.
use super::*;

pub type Profile = [f64; 24];
pub const OBS: usize = 80;
// Observation after transition, reward, terminal, completed wave, status.
pub type Row = [f32; OBS + 4];
pub struct Lane {
    profile: Profile,
    rng: Rng,
    arena: Arena,
    start: u8,
    difficulty: u8,
    bonus: f64,
}

fn schedule(r: &mut Rng, wave: f64, seconds: f64, p: &Profile, danger: u8) -> Vec<[f64; EVENT]> {
    let scale = 1. + danger as f64 * 0.10;
    let (hp, damage, speed) = (
        scale * p[16] / 100.,
        scale * p[17] / 100.,
        p[18] / 100. * if danger == 6 { 1.1 } else { 1. },
    );
    let mut events = Vec::new();
    let major = wave == 20. || (danger >= 2 && matches!(wave as u8, 12 | 17));
    if major {
        for j in 0..if wave == 20. && danger >= 5 { 2 } else { 1 } {
            events.push([
                j as f64,
                700.,
                wave * 155. * hp,
                wave * damage,
                50.,
                135. * speed,
                5.,
                1.,
                300.,
                0.,
                0.,
                0.,
                0.,
            ]);
        }
    }
    let count = (seconds * (1.25 + wave * 0.34) * p[15] / 100.).round() as usize;
    for i in 0..count {
        let t = seconds * (i as f64 + 0.5) / count as f64;
        let x = r.draw();
        let kind = if wave >= 7. && x < 0.04 {
            BUFFER
        } else if wave >= 4. && x < 0.15 {
            CHARGER
        } else if wave >= 3. && x < 0.28 {
            SHOOTER
        } else {
            PURSUER
        };
        let life = (3. + wave.powf(1.45)) * hp;
        let hit = (1. + wave * 0.63) * damage;
        events.push([
            t,
            490. + r.draw() * 480.,
            life,
            hit,
            21.,
            (95. + wave * 4. + r.draw() * 65.) * speed,
            kind as f64,
            0.,
            if kind == SHOOTER { 320. } else { 0. },
            720.,
            610.,
            life * 1.6,
            hit * 1.3,
        ]);
    }
    events.sort_by(|a, b| a[0].total_cmp(&b[0]));
    events
}

fn spawn(p: Profile, r: &mut Rng, w: u8, danger: u8, bonus: f64) -> Result<Arena, &'static str> {
    let [base, armor, dodge, speed, regen, leech, pickup, luck, slots, damage, reach, period, pellets, pierce, bullet, _, _, _, _, size, drain, flags, harvest, xp] =
        p;
    let flags = flags as u32;
    let wave = w as f64;
    let seconds = if w == 20 {
        90.
    } else {
        (15. + wave * 5.).min(60.)
    };
    // An automatic, shared growth curve replaces shopping during movement practice.
    let growth = (wave - 1.) * (1. + harvest / 500.) + bonus;
    let hp = if flags & 8 != 0 {
        1.
    } else {
        (base + growth * 3.).max(1.)
    };
    let params = [
        20.48 * size,
        15.36 * size,
        seconds,
        wave,
        450. * (1. + speed / 100. + growth * 0.009),
        hp,
        hp,
        armor + growth * 0.55,
        (dodge + growth * 0.9) / 100.,
        leech / 100.,
        regen,
        pickup,
        luck,
        0.,
        0.,
        wave,
        0.,
        xp,
        bullet,
        0.,
        drain,
        9999.,
        pierce,
        -40.,
        0.,
    ];
    let max = if flags & 32 != 0 {
        wave.min(24.)
    } else {
        slots
    };
    let n = max.min(1. + (growth * 1.35).floor()) as usize;
    let spec = [
        damage * (1. + growth * 0.20),
        reach,
        period / (1. + growth * 0.03),
        0.04,
        1.6,
    ];
    let events = schedule(r, wave, seconds, &p, danger);
    let mut a = Arena::new(r.0, params, &vec![spec; n], &events)?;
    a.burst = if flags & 1 != 0 {
        30. + growth * 10.
    } else {
        0.
    };
    a.stationary = flags & 2 != 0;
    a.stream = flags & 256 != 0;
    if a.stream {
        a.cash = 50.;
    }
    a.no_heal = flags & 4 != 0;
    a.shield = flags & 8 != 0;
    a.fragile = a.shield;
    a.dodge_cap = if flags & 64 != 0 { 0.9 } else { 0.6 };
    a.pellets = pellets as usize;
    Ok(a)
}

// Eight directional sectors, each with proximity and closing speed of enemies
// and hostile bullets, local crowd density and nearest collectible.
fn sector(v: V) -> usize {
    let x = v.0.abs();
    let y = v.1.abs();
    if y < x * 0.41421356 {
        if v.0 > 0. {
            3
        } else {
            2
        }
    } else if x < y * 0.41421356 {
        if v.1 > 0. {
            1
        } else {
            0
        }
    } else {
        4 + usize::from(v.0 >= 0.) + 2 * usize::from(v.1 >= 0.)
    }
}
impl Lane {
    pub fn new(
        profile: Profile,
        seed: u64,
        start: u8,
        difficulty: u8,
    ) -> Result<Self, &'static str> {
        let mut rng = Rng(seed);
        let wave = if start == 0 {
            1 + (rng.draw() * 20.) as u8
        } else {
            start
        };
        let arena = spawn(profile, &mut rng, wave, difficulty, 0.)?;
        Ok(Self {
            profile,
            rng,
            arena,
            start,
            difficulty,
            bonus: 0.,
        })
    }
    pub fn observe(&self, row: &mut Row) {
        let a = &self.arena;
        let p = &self.profile;
        row[..OBS].fill(0.);
        let basic = [
            a.p.0 / a.size.0,
            a.p.1 / a.size.1,
            a.v.0 / 600.,
            a.v.1 / 600.,
            a.hp / a.max_hp,
            a.max_hp / 100.,
            a.cfg[3] / 20.,
            a.time / a.cfg[2],
            a.cfg[4] / 600.,
            a.cfg[7] / 20.,
            a.cfg[8],
            a.cfg[9],
            a.cfg[10] / 20.,
            a.cfg[11] / 200.,
            a.guns.len() as f64 / 6.,
            a.burst / 100.,
            p[9] / 15.,
            p[10] / 500.,
            p[11],
            p[12] / 4.,
            p[13] / 4.,
            p[15] / 100.,
            p[16] / 100.,
            p[17] / 100.,
            p[20],
            self.difficulty as f64 / 6.,
            a.shield as u8 as f64,
            a.stationary as u8 as f64 - a.stream as u8 as f64,
            a.no_heal as u8 as f64,
            p[22] / 50.,
            p[23],
            self.bonus / 5.,
        ];
        for (v, x) in row.iter_mut().zip(basic) {
            *v = x.clamp(-5., 5.) as f32;
        }
        for e in &a.enemies {
            self.sense(row, e.p, e.v, e.r, 0);
        }
        for b in &a.hostile {
            self.sense(row, b.p, b.v, b.r, 2);
        }
        for o in &a.loot {
            let v = o.p - a.p;
            let i = 32 + sector(v) * 6 + 5;
            row[i] = row[i].max((1. - v.len2().sqrt() / 680.) as f32);
        }
    }
    fn sense(&self, row: &mut Row, pos: V, vel: V, r: f64, offset: usize) {
        let a = &self.arena;
        let v = pos - a.p;
        let dist = v.len2().sqrt().max(1.);
        let s = 32 + sector(v) * 6;
        let proximity = (1. - (dist - r - 21.).max(0.) / 720.) as f32;
        if proximity > row[s + offset] {
            row[s + offset] = proximity;
            row[s + offset + 1] = ((a.v - vel).dot(v) / (dist * 800.)).clamp(-2., 2.) as f32;
        }
        if offset == 0 {
            row[s + 4] = (row[s + 4] + proximity.max(0.) * 0.16).min(1.);
        }
    }
    pub fn advance(&mut self, action: u8, repeat: u8, row: &mut Row) -> Result<(), &'static str> {
        let a = &mut self.arena;
        let (damage, kills, income, level) = (a.damage, a.kills, a.income, a.level);
        for _ in 0..repeat {
            if a.step(action as usize)? != 0 {
                break;
            }
        }
        let flags = self.profile[21] as u32;
        if flags & 16 != 0 && a.level > level {
            let d = a.level - level;
            a.max_hp = (a.max_hp - 2. * d).max(1.);
            a.hp = (a.hp - 2. * d)
                .min(a.max_hp)
                .max(if a.status == 1 { 0. } else { 1. });
            for gun in &mut a.guns {
                gun.damage += d * 0.5;
            }
        }
        let status = a.status;
        let wave = a.cfg[3] as u8;
        let terminal = status == 1 || (status >= 2 && wave == 20);
        let cost = if a.burst > 0. { 0.18 } else { 1. };
        let reward = 0.002 + 0.035 * (a.income - income) + 0.012 * (a.kills - kills) as f64
            - cost * (a.damage - damage) / a.max_hp
            + match status {
                1 => -2.,
                2 | 3 if terminal => 3.,
                2 | 3 => 1.,
                _ => 0.,
            };
        row[OBS..].copy_from_slice(&[
            reward as f32,
            terminal as u8 as f32,
            wave as f32,
            status as f32,
        ]);
        if status != 0 {
            let next = if terminal {
                self.bonus = 0.;
                if self.start == 0 {
                    1 + (self.rng.draw() * 20.) as u8
                } else {
                    self.start
                }
            } else {
                // Better collection buys a small permanent bonus for later waves.
                let pacifist = if flags & 128 != 0 {
                    a.enemies.len() as f64 * 0.65
                } else {
                    0.
                };
                self.bonus = (self.bonus + (a.income + pacifist) / 500.).min(5.);
                wave + 1
            };
            self.arena = spawn(
                self.profile,
                &mut self.rng,
                next,
                self.difficulty,
                self.bonus,
            )?;
        }
        self.observe(row);
        Ok(())
    }
}
