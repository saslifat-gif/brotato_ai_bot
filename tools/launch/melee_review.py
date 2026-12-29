"""Check melee reach against recorded positions, cooldowns and wall-clipped exits.

The target follows its recorded velocity for the range test. For clearance
we also test expanding enemy disks. No presumed kill removes an obstacle.
Only the nearest logged bodies are available. A reachable center is neither
a guaranteed hit nor evidence that another action was an error.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from brotato_ai.control.stop_window import sweep_exits
from brotato_ai.domain.actions import ACTION_VECTORS
from tools.launch.control_timing import adjacent, samples

VECTORS = np.array(list(ACTION_VECTORS.values()))
DELAYS = (0, 1, 2, 3)


def opportunity(frame):
    """Pick a ready weapon that can already cover the nearest target's HP."""
    bodies, weapons = frame["nearby"], frame["weapons"]
    if not bodies or not weapons or frame["left"] <= .4:
        return None
    target = min(bodies, key=lambda b: b["dx"]**2 + b["dy"]**2)
    dist = np.hypot(target["dx"], target["dy"])
    if not max(w["range"] for w in weapons) < dist <= 400 or target["hp"] <= 0:
        return None
    reach = max((w["range"] for w in weapons if w["ready"] and w["damage"] >= target["hp"]), default=0)
    quiet = not any(frame[k] for k in ("warnings", "nearby_shots", "incoming", "nearby_explosions"))
    return target, reach, quiet


def approaches(frame, target, reach, prior, *, hold=9, follow=9, hz=60):
    """A single approach must allow the same two exits for every delay."""
    if min(hold, follow, hz, frame["speed"]) <= 0:
        raise ValueError("positive clock, speed and horizons required")
    arena = np.array([frame["width"], frame["height"]])
    lo, hi = (24., 36.), arena - (24., 12.)
    origin = np.array([frame["x"], frame["y"]])
    speed = frame["speed"]
    step = speed / hz
    delays = np.array(DELAYS)[:, None]
    coasts = np.clip(origin + delays * step * VECTORS[prior], lo, hi)
    paths = np.clip(coasts[:, None] + hold * step * VECTORS, lo, hi)
    center = origin + (target["dx"], target["dy"])
    goal = center + (delays + hold) * (target["vx"], target["vy"]) / hz
    close = np.linalg.norm(paths - goal[:, None], axis=2).max(axis=0) <= reach
    if not close.any():
        return False, (), ()
    bodies = frame["nearby"]
    centers = origin + [(e["dx"], e["dy"]) for e in bodies]
    velocity = [(e["vx"], e["vy"]) for e in bodies]
    # The recorded Chopper run has a 21-unit player radius.
    radii = [21. + e["radius"] for e in bodies]
    options = {"linear": [], "disk": []}
    for action in np.flatnonzero(close):
        start = paths[:, action]
        end = np.clip(start[:, None] + step * follow * VECTORS[1:], lo, hi)
        mobile = np.linalg.norm(end - start[:, None], axis=2).min(axis=0) >= .75 * step * follow
        for model, safe in options.items():
            results = sweep_exits(origin, arena, speed, prior, action, centers, velocity, radii,
                                  [False]*len(bodies), delays=DELAYS, holds=(hold,), follow=follow,
                                  hz=hz, model=model)
            if (mobile & (results.min(axis=(0, 1)) > 0)).sum() >= 2:
                safe.append(int(action))
    return True, tuple(options["linear"]), tuple(options["disk"])


def observed(rows, index, target, reach, safe, hold):
    """Integrate contiguous recorded displacements at observation boundaries."""
    start = rows[index]["frame"]
    clock = rows[index]["physics_hz"]
    offset = np.array([target["dx"], target["dy"]])
    velocity = np.array([target["vx"], target["vy"]])
    position = np.zeros(2)
    chosen = reached = False
    elapsed = 0
    for i in range(index, len(rows)):
        r = rows[i]
        if i > index and not adjacent(rows[i-1], r):
            break
        end = r["next_frame"] - start
        if end > hold + max(DELAYS) or end <= elapsed:
            break
        elapsed = end
        position += (r["dx"], r["dy"])
        reached |= bool(np.linalg.norm(offset + velocity * elapsed / clock - position) <= reach)
        chosen |= r["action"] in safe
    return (chosen, reached) if elapsed >= hold else None


def review(frames, rows, *, hold=9, follow=9):
    """Rows are acknowledged control intervals from the same match."""
    index = {(row["wave"], row["tick"]): i for i, row in enumerate(rows)}
    totals = Counter()
    for f in frames:
        data = opportunity(f)
        if data is None:
            continue
        totals["outside"] += 1
        target, reach, quiet = data
        if not reach:
            continue
        totals["ready"] += 1
        if not quiet:
            continue
        totals["quiet"] += 1
        i = index.get((f["wave"], f["tick"]))
        if not i or not adjacent(rows[i-1], rows[i]):
            continue
        totals["traced"] += 1
        row = rows[i]
        close, linear, disk = approaches(f, target, reach, rows[i-1]["action"],
                                         hold=hold, follow=follow, hz=row["physics_hz"])
        totals["reachable"] += int(close)
        totals["linear"] += int(bool(linear))
        if not disk:
            continue
        totals["disk"] += 1
        action = row["action"]
        if action in disk:
            group = "matched"
        elif VECTORS[action] @ (target["dx"], target["dy"]) <= 0:
            group = "away"
        else:
            group = "other"
        totals[group] += 1
        history = observed(rows, i, target, reach, disk, hold)
        if history is None:
            totals[group+"_incomplete"] += 1
            continue
        chosen, reached = history
        totals[group+"_used"] += int(chosen)
        totals[group+"_reached"] += int(reached)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match", type=Path)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, default=8)
    p.add_argument("--hold", type=int, default=9)
    p.add_argument("--follow", type=int, default=9)
    args = p.parse_args()
    rows = [r for r in samples(args.match/"control-timing.jsonl")
            if args.first <= r["wave"] <= args.last]
    with (args.match/"combat.jsonl").open() as source:
        frames = (json.loads(line) for line in source if line.endswith("\n"))
        selected = (r for r in frames if args.first <= r["wave"] <= args.last)
        print(json.dumps(review(selected, rows, hold=args.hold, follow=args.follow), sort_keys=True))


if __name__ == "__main__":
    main()
