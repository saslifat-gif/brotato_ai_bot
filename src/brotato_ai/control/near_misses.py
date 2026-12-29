"""Measure completed movement around fast threats, independently of intentions."""
from __future__ import annotations

from math import hypot

from brotato_ai.control.enemy_profiles import committed_dash, vec
from brotato_ai.domain.offense import ATTACK_BUILDS


def segment_gap(start, end):
    """Closest centre distance along one observed relative-motion segment."""
    x, y = start
    dx, dy = end[0]-x, end[1]-y
    t = min(1., max(0., -(x*dx+y*dy)/max(.001, dx*dx+dy*dy)))
    return hypot(x+t*dx, y+t*dy)


def measured_pass(recent, now, seen):
    """Report a completed pass only after an observed change in movement.

    Compare a short path with coasting on the old velocity. Restrict both to
    the same recorded actor positions. The two circles must never intersect
    on the actual path. Don't credit a contact followed by a random dodge.
    """
    if (len(recent) < 5 or now.get("phase") != "combat" or now.get("contacts")
            or (now.get("combat") or {}).get("character_id") not in ATTACK_BUILDS):
        return None
    end = now.get("published_at_ms")
    if not end or not now.get("player", {}).get("position"):
        return None
    wave = now["wave"]["number"]
    px, py = vec(now["player"]["position"])
    possible = []
    for key, bullet in (("projectiles", True), ("enemies", False)):
        for obj in now.get(key, ()):
            uid = obj.get("runtime_id")
            if (not uid or obj.get("dead") or not obj.get("position") or (wave, uid) in seen
                    or not (obj.get("radius") or 0) > 0):
                continue
            if bullet:
                if (not obj.get("hostile", True) or obj.get("id") in (
                        "playerprojectiles", "enemyprojectiles", "projectiles")):
                    continue
            elif not committed_dash(obj):
                continue
            x, y = vec(obj["position"])
            distance = hypot(x-px, y-py)
            size = obj["radius"] + (now["player"].get("radius") or 21)
            if size + 3 < distance < size + 110.:
                possible.append((key, uid, size, distance, bullet))
    if not possible:
        return None
    frames = [s for s, _ in recent if s.get("phase") == "combat" and s["wave"]["number"] == wave
              and s.get("published_at_ms") and s.get("player", {}).get("position")]
    if len(frames) < 5:
        return None
    frames = frames[-6:] + [now]
    start = frames[0]["published_at_ms"]
    if not 145 <= end-start <= 390:
        return None
    first = frames[0]["player"]
    x0, y0 = vec(first["position"])
    vx, vy = vec(first.get("velocity"))
    age = (end-start)*.001
    if hypot(px-x0-age*vx, py-y0-age*vy) < 20:
        return None
    if any(b["published_at_ms"]-a["published_at_ms"] not in range(1, 105)
           or b.get("contacts") or b["player"]["health"] < a["player"]["health"]
           for a, b in zip(frames, frames[1:])):
        return None
    for key, uid, size, distance, bullet in possible:
        path, predicted = [], []
        for s in frames:
            obj = next((a for a in s.get(key, ()) if a.get("runtime_id") == uid
                        and not a.get("dead") and a.get("position")), None)
            if obj is None:
                break
            x, y = vec(obj["position"])
            ux, uy = vec(s["player"]["position"])
            elapsed = (s["published_at_ms"]-start)*.001
            path.append((x-ux, y-uy))
            predicted.append((x-x0-vx*elapsed, y-y0-vy*elapsed))
        if len(path) != len(frames):
            continue
        # A receding actor must have passed the point of closest approach.
        if distance <= hypot(*path[-2]) or hypot(*path[0]) <= size+18:
            continue
        closest = min(map(segment_gap, path, path[1:]))
        if (3. <= closest-size <= 42. and distance-closest >= 5.
                and min(map(segment_gap, predicted, predicted[1:])) <= size-3.):
            seen.append((wave, uid))
            return dict(wave=wave, tick=now.get("tick"), seconds_left=now["wave"].get("time_left"),
                        kind="projectile" if bullet else "charge", clearance=round(closest-size, 1),
                        elapsed_ms=end-start, hp=now["player"]["health"])
    return None

