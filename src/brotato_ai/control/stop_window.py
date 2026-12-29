"""Finite-horizon stop and resume tests with wall-clipped motion.

Every control is a direction index. A fixed old input coasts for D steps.
Either continue the selected move or wait stationary for B steps. Then try
each of the eight moving exits for H steps. Obstacles are never removed by
assumed hits. A positive result is conditional on the observed actors,
radii, constant speeds and the specified models continuing to hold.
"""
from __future__ import annotations

import numpy as np

from brotato_ai.control.reachability import _sweep
from brotato_ai.domain.actions import ACTION_VECTORS


_DIRECTIONS = np.array(list(ACTION_VECTORS.values()))


def sweep_exits(origin, extent, speed, prior, choice, centers, velocities, radii, turns,
                *, delays=(1, 2), holds=(2, 3, 4), follow=4, hz=60., model="pursuit",
                inset=(24., 36., 12.), per_step=False):
    """Return [delay, hold, exit] worst surface clearance, in distance units.

    Motion is linear between successive physics positions. At each step
    a pursuing actor with a turn flag can redirect at its observed speed.
    The disk model allows any path up to the measured speed, using an
    expanding reachable disk at the end of each step for the whole step.
    The latter is conservative by up to one step's travel per segment.
    A zero hold evaluates a direct turn once the prior input ends.
    For contact review, per_step=True returns signed gaps with two extra
    axes [step, actor]. Steps past a path's horizon have infinite gap.
    """
    if model not in {"pursuit", "linear", "disk"}:
        raise ValueError("unsupported motion model")
    if (not delays or not holds or min(delays) < 0 or min(holds) < 0 or follow < 1
            or min(speed, hz) <= 0 or not 0 <= prior <= 8 or not 0 <= choice <= 8):
        raise ValueError("invalid clock or control")
    side, top, bottom = inset
    low, high = np.array([side, top]), np.subtract(extent, (side, bottom))
    x, v, r, steer = (np.asarray(a, dtype=float) for a in (centers, velocities, radii, turns))
    if (x.shape != (len(x), 2) or not len(x) or v.shape != x.shape
            or r.shape != (len(x),) or steer.shape != r.shape or (r < 0).any()
            or not all(np.isfinite(a).all() for a in (origin, x, v, r, speed, hz, low, high))):
        raise ValueError("invalid actor geometry")
    k, b, e = np.meshgrid(delays, holds, np.arange(1, 9), indexing="ij")
    size = k.shape
    k, b, e = (q.ravel() for q in (k, b, e))
    player = np.broadcast_to(origin, (len(k), 2))
    actor = np.broadcast_to(x, (len(k), *x.shape))
    best = np.full(len(k), np.inf)
    length = int(max(delays)+max(holds)+follow)
    if per_step:
        gaps = np.full((*size, length, len(x)), np.inf)
        paths = gaps.reshape(len(k), length, len(x))
    rates = np.linalg.norm(v, axis=1)
    for step in range(length):
        act = np.where(step < k, prior, np.where(step < k+b, choice, e))
        moved = np.clip(player + _DIRECTIONS[act] * (speed/hz), low, high)
        rel = actor - player[:, None]
        if model == "disk":
            end = actor
            margin = r + rates * ((step+1)/hz)
        else:
            velocity = v
            if model == "pursuit":
                direction = -rel / np.maximum(1e-9, np.linalg.norm(rel, axis=2, keepdims=True))
                velocity = np.where(steer[:, None], direction * rates[:, None], v)
            end = actor + velocity/hz
            margin = r
        delta = end - moved[:, None] - rel
        gap = _sweep(rel, delta, 1.) - margin
        active = step < k+b+follow
        if per_step:
            paths[active, step] = gap[active]
        else:
            np.minimum(best, gap.min(axis=1), out=best, where=active)
        actor, player = end, moved
    return gaps if per_step else best.reshape(size)


def tap_clearances(origin, extent, speed, prior, centers, rates, radii):
    """Minimum disk-model gap on each exit for a two-step stop at 60 Hz.

    Simultaneously check 0–3 old-input steps and four more steps after
    release. Use the full four-step path even when a newer action could
    arrive earlier. No beneficial effect of a shot enters this bound.
    """
    origin, centers, rates, radii = map(np.asarray, (origin, centers, rates, radii))
    step = speed/60.
    low, high = (24., 36.), np.subtract(extent, (24., 12.))
    delay = np.arange(4)
    stops = np.clip(origin + delay[:, None]*step*_DIRECTIONS[prior], low, high)
    # Check the coast and the most advanced obstacle disk during the pause.
    old = centers - stops[:-1, None]
    travel = (stops[:-1]-stops[1:])[:, None]
    coast = (_sweep(old, travel, 1.) - radii - delay[1:, None]*rates/60.).min()
    if coast <= 0:
        return np.full(8, coast)
    gaps = (np.linalg.norm(centers-stops[:, None], axis=-1) -
            radii - (delay[:, None]+2)*rates/60.)
    if gaps.min() <= 0:
        return np.full(8, gaps.min())
    paths = np.clip(stops[:, None, None] +
                    step*_DIRECTIONS[None, 1:, None]*np.arange(5)[None, None, :, None],
                    low, high)
    rel = centers - paths[:, :, :-1, None]
    delta = paths[:, :, :-1, None] - paths[:, :, 1:, None]
    elapsed = delay[:, None] + np.arange(3, 7)
    swept = _sweep(rel, delta, 1.) - radii - elapsed[:, None, :, None]*rates/60.
    # A wall-clipped heading can be a second stop in disguise.
    advance = np.linalg.norm(paths[:, :, -1]-stops[:, None], axis=-1)
    return np.where(advance.min(axis=0) >= 2.5*step,
                    np.minimum(min(coast, gaps.min()), swept.min(axis=(0, 2, 3))), -np.inf)
