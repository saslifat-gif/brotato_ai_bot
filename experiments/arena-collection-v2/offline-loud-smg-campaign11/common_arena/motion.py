"""24 Hz control, with time for the previous input to take effect."""
from math import hypot
from brotato_ai.domain.actions import ACTION_VECTORS

STEP = 1 / 24


def xy(o, key="position"):
    v = o[key]
    return v["x"], v["y"]


def bounds(s):
    # Recorded player centers differ from the circular damage radius.
    a = s["arena"]
    return (24., a["width"] - 24.), (36., a["height"] - 12.)


def clamp(x, b):
    return min(max(x, b[0]), b[1])


def speed(s):
    c = s["combat"]
    return max(hypot(*xy(s["player"], "velocity")), c["move_speed"])


def path(s, action, delay, dt=STEP):
    """Return piecewise linear segments, splitting on delayed turns and walls."""
    p = s["player"]
    x, y = xy(p)
    vx, vy = xy(p, "velocity")
    ax, ay = ACTION_VECTORS[action]
    ux, uy = speed(s) * ax, speed(s) * ay
    bx, by = bounds(s)
    delay = min(dt, delay)
    for duration, u, v in ((delay, vx, vy), (dt-delay, ux, uy)):
        cuts = [duration]
        for pos, vel, b in ((x, u, bx), (y, v, by)):
            if vel:
                t = (b[int(vel > 0)] - pos) / vel
                if 0 < t < duration:
                    cuts.append(t)
        prior = 0
        for stop in sorted(set(cuts)):
            seconds = stop - prior
            if seconds > 0:
                nx, ny = clamp(x+u*seconds, bx), clamp(y+v*seconds, by)
                yield seconds, x, y, nx, ny, u, v
                x, y = nx, ny
            prior = stop
