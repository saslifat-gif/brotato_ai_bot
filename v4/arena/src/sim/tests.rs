use super::*;

fn cfg() -> [f64; PARAMS] {
    [
        2048., 1536., 2., 17., 600., 73., 73., 9., 0., 0., 0., 120., 0., 0., 0., 0., 0., 1., 3000.,
        0., 0., 999., 0., 0., 0.,
    ]
}
fn mob(kind: u8) -> [f64; EVENT] {
    [
        0.,
        850.,
        552.,
        28.,
        26.,
        150.,
        kind as f64,
        0.,
        0.,
        0.,
        0.,
        1379.,
        35.,
    ]
}
const G: [[f64; GUN]; 1] = [[20., 500., 0.12, 0., 1.5]];
fn world() -> Arena {
    Arena::new(31, cfg(), &G, &[]).unwrap()
}

#[test]
fn unarmed_burst_and_one_hit_shield() {
    let mut a = Arena::new(1, cfg(), &[], &[]).unwrap();
    a.burst = 40.;
    a.enemies.push(Mob::from_event(mob(0), a.p, 0., 1.));
    a.enemies[0].hp = 35.;
    a.hurt(5.);
    assert_eq!(a.kills, 1);
    assert_eq!(a.fired, 0);
    a.hurt(5.);
    assert_eq!(a.kills, 1);
    let mut b = world();
    b.shield = true;
    b.fragile = true;
    b.hurt(1.);
    assert_eq!(b.hp, 73.);
    b.time = 1.;
    b.hurt(1.);
    assert_eq!(b.hp, 0.);
}

#[test]
fn stationary_only_and_multishot() {
    let mut a = world();
    a.enemies
        .push(Mob::from_event(mob(0), a.p + V(80., 0.), 0., 1.));
    a.stationary = true;
    a.pellets = 3;
    a.v = V(100., 0.);
    a.fire();
    assert_eq!(a.fired, 0);
    a.v = V(0., 0.);
    a.fire();
    assert_eq!(a.fired, 3);
    assert_ne!(a.friendly[0].v, a.friendly[1].v);
}

#[test]
fn step_rate_lag_and_terminal() {
    let mut a = world();
    a.step(4).unwrap();
    assert!((a.p.0 - 1034.).abs() < 1e-6);
    for _ in 1..48 {
        a.step(4).unwrap();
    }
    assert_eq!(a.status, 2);
    assert_eq!(a.ticks, 48);
    assert!((a.time - 2.).abs() < 1e-8);
    assert_eq!(a.p.0, 2024.);
    assert!(a.step(1).is_err());
}
#[test]
fn rejects_bad_input() {
    let mut c = cfg();
    c[2] = f64::NAN;
    assert!(Arena::new(0, c, &G, &[]).is_err());
    let mut e = mob(0);
    e[0] = 1.;
    assert!(Arena::new(0, cfg(), &G, &[e, mob(0)]).is_err());
    let mut a = world();
    assert!(a.step(9).is_err());
    assert_eq!(a.ticks, 0);
}
#[test]
fn boost_is_single_and_local() {
    let mut a = world();
    for (i, k) in [BUFFER, PURSUER, PURSUER].iter().enumerate() {
        a.enemies
            .push(Mob::from_event(mob(*k), V(i as f64 * 160., 0.), 0., 1.));
    }
    assert_eq!(a.enemies[1].speed(1.), 195.);
    assert_eq!(a.enemies[1].speed(25.), 600.);
    a.time = 0.4;
    a.attacks();
    assert_eq!(a.buffs, 1);
    assert_eq!(a.enemies[1].speed(10.), 675.);
    assert_eq!(a.enemies[1].damage, 35.);
    assert_eq!(a.enemies[2].hp, 552.);
    a.enemies[1].hp = 120.;
    a.time = 5.;
    a.attacks();
    assert_eq!(a.enemies[1].hp, 120.);
}
#[test]
fn swept_collision_and_near_miss() {
    assert!(sweep(V(-100., 2.), V(200., 0.), 5.).is_some());
    assert!(sweep(V(-100., 6.), V(200., 0.), 5.).is_none());
    assert_eq!(sweep(V(0., 0.), V(0., 0.), 1.), Some(0.));
}
#[test]
fn piercing_does_not_double_hit() {
    let mut a = world();
    a.cfg[22] = 1.;
    a.cfg[23] = -20.;
    for i in 1..=3 {
        let mut m = Mob::from_event(mob(0), a.p + V(i as f64 * 50., 0.), 0., 1.);
        m.id = i;
        a.enemies.push(m);
    }
    a.fire();
    a.impact(0.06);
    assert_eq!(a.enemies[0].hp, 532.);
    assert_eq!(a.enemies[1].hp, 536.);
    assert_eq!(a.enemies[2].hp, 552.);
    assert_eq!(a.hits, 2);
}
#[test]
fn projectile_can_miss_moving_target() {
    let mut a = world();
    a.enemies
        .push(Mob::from_event(mob(0), a.p + V(150., 0.), 0., 1.));
    a.fire();
    a.enemies[0].p.1 += 120.;
    a.impact(0.06);
    assert_eq!((a.fired, a.hits), (1, 0));
}
#[test]
fn lethal_hit_precedes_regeneration() {
    let mut c = cfg();
    c[5] = 1.;
    c[10] = 300.;
    let mut a = Arena::new(1, c, &G, &[]).unwrap();
    a.enemies.push(Mob::from_event(mob(0), a.p, 0., 1.));
    assert_eq!(a.step(1), Ok(1));
    assert_eq!(a.hp, 0.);
}
#[test]
fn a_later_boss_blocks_early_victory() {
    let mut c = cfg();
    c[3] = 20.;
    let mut m = mob(MAJOR);
    m[7] = 1.;
    let mut future = m;
    future[0] = 1.;
    let mut a = Arena::new(2, c, &G, &[m, future]).unwrap();
    a.spawn();
    a.enemies[0].p = a.p + V(35., 0.);
    a.enemies[0].hp = 1.;
    assert_eq!(a.step(0), Ok(0));
    assert_eq!(a.bosses, 1);
    while a.cursor < 2 {
        a.step(0).unwrap();
    }
    a.enemies[0].p = a.p + V(35., 0.);
    a.enemies[0].hp = 1.;
    assert_eq!(a.step(0), Ok(3));
}
#[test]
fn seed_reproducibility_and_future_isolation() {
    let mut e = mob(PURSUER);
    e[0] = 1.;
    let mut a = Arena::new(1, cfg(), &G, &[e]).unwrap();
    let mut b = Arena::new(1, cfg(), &G, &[e]).unwrap();
    let mut c = world();
    for t in 0..48 {
        if t < 24 {
            assert_eq!(a.p, c.p);
            assert_eq!(a.enemies.len(), c.enemies.len());
        }
        for q in [&mut a, &mut b, &mut c] {
            q.step(t % 9).unwrap();
        }
        assert_eq!(
            (a.hp, a.kills, a.p, a.income, a.hits, a.status),
            (b.hp, b.kills, b.p, b.income, b.hits, b.status)
        );
    }
}
