"""Score a moving, oriented slash from its collision keyframes."""

from math import cos, sin
from collections.abc import Mapping

from brotato_ai.control.circle_risk import number


def _swept_gap(a, b):
    """Minimum signed clearance to a box with four linearly moving faces.

    At a fixed time the largest face gap determines whether we are inside.
    Its minimum is at an endpoint or where two competing faces cross.
    Padding the faces by player radius is conservative at the four corners.
    """
    left, right = max(a), max(b)
    if a.index(left) == b.index(right):
        return min(left, right)
    best = min(left, right)
    for i in range(4):
        for j in range(i):
            start = a[i] - a[j]
            end = b[i] - b[j]
            if start * end < 0:
                t = start / (start - end)
                best = min(
                    best, max(x + (y - x) * t for x, y in zip(a, b, strict=True))
                )
    return best


def slash_risk(w, px, py, player_radius, speed, movement):
    """Project only the damaging part of a slash, in the hitbox's local axes."""
    delay = 0.0 if w.get("active") else max(0.0, number(w.get("time_to_activate")))
    end = min(1.0, delay + number(w.get("duration")))
    if end <= delay:
        return 0.0
    velocity = w.get("velocity")
    velocity = velocity if isinstance(velocity, Mapping) else {}
    vx = movement[0] * speed - number(velocity.get("x"))
    vy = movement[1] * speed - number(velocity.get("y"))
    angle = number(w.get("rotation"))
    c, s = cos(angle), sin(angle)
    previous = None
    closest = float("inf")
    first_gap = last_gap = None
    for row in w["slash_frames"]:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            continue
        t, cx, cy, hx, hy = map(number, row)
        if hx <= 0 or hy <= 0:
            continue
        dx, dy = px - cx + t * vx, py - cy + t * vy
        x, y = c * dx + s * dy, -s * dx + c * dy
        hx += player_radius
        hy += player_radius
        faces = (x - hx, -x - hx, y - hy, -y - hy)
        if previous is not None:
            t0, a = previous
            if min(t, end) > max(t0, delay):
                b = faces
                if t0 < delay:
                    u = (delay - t0) / (t - t0)
                    a = tuple(x + u * (y - x) for x, y in zip(a, b, strict=True))
                if t > end:
                    u = (end - max(t0, delay)) / (t - max(t0, delay))
                    b = tuple(x + u * (y - x) for x, y in zip(a, b, strict=True))
                if first_gap is None:
                    first_gap = max(a)
                last_gap = max(b)
                closest = min(closest, _swept_gap(a, b))
        if t >= end:
            break
        previous = t, faces

    if closest > 0:
        return 4.0 * max(0.0, 1.0 - closest / 42.0) ** 2
    # If already inside, the first contact is unavoidable. Prefer a quick exit.
    escape = 0.0
    if delay == 0 and first_gap <= 0:
        escape = min(1.0, max(0.0, last_gap - first_gap) / max(1.0, speed * end))
    return (16.0 + min(4.0, -closest / 10.0)) * (1.0 - 0.25 * escape)
