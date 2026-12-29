"""Geometry of a speed-limited point with a delayed, piecewise constant input.

Each obstacle is a center relative to the observed position, a constant
velocity, and the sum of the two collision radii. Time is in seconds.
Positive margins mean separation. All sweeps include segment endpoints.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt

import numpy as np


@dataclass(frozen=True)
class Bound:
    time: float
    distance: float


def free_bound(relative, velocity, speed, horizon):
    """Upper bound on attainable minimum distance, even with arbitrary steering.

    Every admissible position at t is inside a disk of radius speed*t.
    The farthest point from an approaching center is at distance
    |relative + velocity*t| + speed*t. Minimize this convex function
    analytically on [0, horizon]. Works at zero miss distance as well.
    """
    x, y = relative
    vx, vy = velocity
    if min(speed, horizon) < 0 or not all(map(isfinite, (x, y, vx, vy, speed, horizon))):
        raise ValueError("need finite coordinates and nonnegative speed and horizon")
    c = hypot(vx, vy)
    if c <= speed:
        return Bound(0., hypot(x, y))
    # tau is the time of closest approach to a fixed point, b its distance.
    tau = -(x*vx + y*vy) / (c*c)
    b = abs(x*vy - y*vx) / c
    t = max(0., min(horizon, tau - speed*b / (c*sqrt((c-speed)*(c+speed)))))
    return Bound(t, hypot(x + vx*t, y + vy*t) + speed*t)


def _sweep(x, v, dt):
    """Closest separation on each segment, avoiding singularities at equal velocity."""
    vv = np.sum(v*v, axis=-1)
    projection = -np.sum(x*v, axis=-1)
    tau = np.divide(projection, vv, where=vv > 0, out=np.zeros_like(projection))
    return np.linalg.norm(x + np.clip(tau, 0., dt)[..., None]*v, axis=-1)


def robust_margins(centers, velocities, radii, previous, controls, delays, first, horizon):
    """Worst signed clearance for each ordered pair of velocities.

    All delays share the same first and second controls (open loop).
    The old velocity lasts for each tested delay, then the first for
    'first' seconds and the second to a common absolute horizon. A late
    switch is clipped to the horizon. The diagonal is the held-input
    baseline. This is a finite uncertainty set, not a continuous bound
    on all possible delays, and assumes free space with linear motion.
    """
    x, v, r, old, u = [np.asarray(a, dtype=float)
                       for a in (centers, velocities, radii, previous, controls)]
    delays = tuple(delays)
    if (x.ndim != 2 or x.shape[1] != 2 or len(x) == 0 or v.shape != x.shape
            or r.shape != (len(x),) or np.any(r < 0) or old.shape != (2,)
            or u.ndim != 2 or u.shape[1] != 2 or not len(u) or not delays
            or min(first, horizon, *delays) < 0
            or not all(np.isfinite(a).all() for a in (x, v, r, old, u, delays, first, horizon))):
        raise ValueError("need finite planar positions and velocities, radii and times")
    result = np.full((len(u), len(u)), np.inf)
    relative = v[None, :, :] - u[:, None, :]
    for lag in delays:
        coast = min(lag, horizon)
        run = min(first, horizon - coast)
        p = x + coast*(v-old)
        q = p + run*relative
        prefix = (_sweep(x, v-old, coast) - r).min()
        segment = (_sweep(p, relative, run) - r).min(axis=1)
        suffix = (_sweep(q[:, None], relative[None], max(0., horizon-coast-run)) - r).min(axis=2)
        np.minimum(result, np.minimum(prefix, np.minimum(segment[:, None], suffix)), out=result)
    return result


def infer_steps(displacement, old, new, elapsed_steps, *, hz=60., tolerance=.01):
    """Uniquely recover the old-input count from displacement and known velocities.

    Reject turns with ambiguous explanations, wall clipping, speed changes
    or unmodeled disturbances large enough to violate the fit.
    """
    if (not isinstance(elapsed_steps, int) or elapsed_steps < 1
            or hz <= 0 or tolerance < 0 or not all(map(isfinite, (hz, tolerance)))):
        raise ValueError("need a positive integer step count and positive rate")
    candidates = []
    for k in range(elapsed_steps+1):
        ex = (k*old[0] + (elapsed_steps-k)*new[0])/hz - displacement[0]
        ey = (k*old[1] + (elapsed_steps-k)*new[1])/hz - displacement[1]
        if hypot(ex, ey) <= tolerance:
            candidates.append(k)
    return candidates[0] if len(candidates) == 1 else None
