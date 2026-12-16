"""Earliest approach during a circular warning's active interval."""
from math import hypot, isfinite


def number(v, fallback=0.):
    try:
        n = float(v)
    except (ValueError, TypeError):
        return fallback
    return n if isfinite(n) else fallback


def circle_risk(w, px, py, player_radius, speed, movement):
    pos = w.get("position") or {}
    motion = w.get("velocity") or {}
    delay = 0. if w.get("active") else max(0., number(w.get("time_to_activate")))
    duration = max(.04, number(w.get("duration"), .15))
    # Do not extrapolate a single movement command for more than one second.
    if delay > 1.:
        return 0.
    end = min(1., delay + duration)
    rx, ry = number(pos.get("x")) - px, number(pos.get("y")) - py
    vx = number(motion.get("x")) - movement[0] * speed
    vy = number(motion.get("y")) - movement[1] * speed
    t = max(delay, min(end, -(rx*vx + ry*vy) / max(1., vx*vx + vy*vy)))
    edge = hypot(rx+t*vx, ry+t*vy) - max(1., number(w.get("radius"), 40.)) - player_radius
    # A player already inside needs a direction out, even if all actions overlap.
    exit_gap = hypot(rx+end*vx, ry+end*vy) - hypot(rx+t*vx, ry+t*vy)
    escape = min(1., max(0., exit_gap) / max(1., speed * max(.04, end-t)))
    if edge <= 0.:
        if delay > 0. or hypot(rx, ry) > player_radius + number(w.get("radius"), 40.):
            escape = 0.
        return (14. + min(4., -edge / 10.)) * (1. - .25*escape)
    return 4. * max(0., 1. - edge/42.)**2
