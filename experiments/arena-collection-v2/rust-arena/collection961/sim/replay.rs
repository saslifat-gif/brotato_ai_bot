use super::*;

/// Motion diagnostic only, not a second simulation loop. Uses the same Mob
/// integrator, steering lag and collision function as live arena steps.
/// Actor: x,y,r,observed speed,base speed,boosted flag,accelerate flag.
/// Player rows: relative time, x,y,vx,vy. No future actor input.
pub fn forecast(actor: [f64; 7], path: &[[f64; 5]]) -> Option<[f64; 3]> {
    if path.len() < 2
        || !actor
            .iter()
            .chain(path.iter().flatten())
            .all(|v| v.is_finite())
    {
        return None;
    }
    let [x, y, r, v, base, boosted, ramp] = actor;
    let kind = if ramp != 0. { PURSUER } else { 0 };
    let walk = base * if boosted != 0. { 1.5 } else { 1. };
    // Elapsed acceleration cycles are latent. Estimate from the first frame only.
    let age = if ramp != 0. {
        ((v - walk) / 45.).round().clamp(0., 10.) + 0.5
    } else {
        0.
    };
    let spec = [0., 0., 1., 1., r, walk, kind as f64, 0., 0., 0., 0., 0., 0.];
    let mut a = Mob::from_event(spec, V(x, y), -age, 1.);
    let mut vel = V(path[0][3], path[0][4]);
    let mut gap = f64::INFINITY;
    for s in path.windows(2) {
        let from = s[0];
        let to = s[1];
        let dt = to[0] - from[0];
        if !(0. ..=1.).contains(&dt) || dt == 0. {
            return None;
        }
        let start = V(from[1], from[2]);
        let u = (V(to[1], to[2]) - start) * (1. / dt);
        let mut elapsed = 0.;
        while elapsed + 1e-9 < dt {
            let h = (1. / 60_f64).min(dt - elapsed);
            let p = start + u * elapsed;
            a.move_to(
                p - vel * (1. / 60.),
                from[0] - path[0][0] + elapsed,
                h,
                V(2048., 1536.),
            );
            let rel = a.old - p;
            let d = a.p - a.old - u * h;
            let f = (-rel.dot(d) / d.len2().max(1e-12)).clamp(0., 1.);
            gap = gap.min((rel + d * f).len2().sqrt() - r - 21.);
            debug_assert_eq!(
                sweep(rel, d, r + 21.).is_some(),
                (rel + d * f).len2() <= (r + 21.).powi(2)
            );
            elapsed += h;
            vel = u;
        }
    }
    Some([a.p.0, a.p.1, gap])
}
