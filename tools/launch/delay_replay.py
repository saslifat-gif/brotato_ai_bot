"""Offline local geometry for the snapshots preceding a recorded health drop.

Reports feasibility under constant velocity for the recorded subset of
centers only. A successful path in this surrogate can fail with unobserved
obstacles, changing velocities, a new warning or inaccurate radii. A hit
may be intentional. No recorded commands or outcomes are modified.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from brotato_ai.control.reachability import free_bound, robust_margins
from brotato_ai.domain.actions import ACTION_VECTORS

DIRECTIONS = np.array(list(ACTION_VECTORS.values()))


def xy(p):
    return np.array((p["x"], p["y"]), dtype=float)


def compare(event, index, delays=(1, 2), horizon=5, switch=1, hz=60.):
    """Compare every held command to every pair at a fixed switch time."""
    f = event["frames"][index]
    before = event["frames"][index-1]
    if not event.get("speed") or before.get("action") is None or not f.get("player"):
        return {"skip": "missing"}
    player = f["player"]
    origin = xy(player["position"])
    speed = float(event["speed"])
    box = event.get("arena") or {}
    if not all(box.get(k) for k in ("width", "height")):
        return {"skip": "missing"}
    if min(origin[0]-24, origin[1]-36, box["width"]-24-origin[0],
           box["height"]-12-origin[1]) < speed*horizon/hz:
        return {"skip": "wall"}
    actors = [a for a in f.get("enemies", []) + f.get("projectiles", [])
              if a.get("hostile", True) and a.get("position") and a.get("velocity")
              and a.get("radius") and a["id"] not in ("playerprojectiles", "enemyprojectiles",
                                                       "projectiles")]
    if not actors or not player.get("radius"):
        return {"skip": "missing"}
    x = np.array([xy(a["position"]) for a in actors]) - origin
    v = np.array([xy(a["velocity"]) for a in actors])
    r = np.array([float(a["radius"])+player["radius"] for a in actors])
    if np.any(np.linalg.norm(x, axis=1) <= r):
        return {"skip": "overlap"}
    u = DIRECTIONS*speed
    old = u[before["action"]]
    m = robust_margins(x, v, r, old, u, [k/hz for k in delays], switch/hz, horizon/hz)
    held = np.diag(m)
    best_a, best_b = np.unravel_index(m.argmax(), m.shape)
    result = dict(tick=f["tick"], wave=event["wave"], warnings=len(f.get("warnings") or ()),
                  speed=speed, held=float(held.max()), pair=float(m.max()), a=int(best_a),
                  b=int(best_b), recorded=int(f["action"]))
    # If one reachable disk is entirely inside any collision region for
    # even a single admissible lag, robust avoidance cannot be guaranteed.
    if result["pair"] <= 0:
        result["bound"] = float(min(
            free_bound(p+(vel-old)*(k/hz), vel, speed, (horizon-k)/hz).distance-size
            for p, vel, size in zip(x, v, r) for k in delays))
    return result


def review(paths, delays, horizon, switch, exclude=()):
    counts, examples = Counter(), []
    for path in paths:
        opening = json.loads(path.with_name("opening.json").read_text())
        names = {a["selection"].removeprefix("character_") for a in opening["choices"]}
        if names.intersection(exclude) or "difficulty_5" not in names:
            continue
        counts["sessions_with_drops"] += 1
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                event = json.loads(line)
                counts["drops"] += 1
                opportunity = False
                for i in range(1, len(event["frames"])):
                    c = compare(event, i, delays=delays, horizon=horizon, switch=switch)
                    if "skip" in c:
                        counts["skip_"+c["skip"]] += 1
                        continue
                    counts["examined"] += 1
                    counts["with_warnings"] += bool(c["warnings"])
                    if c["held"] > 0:
                        counts["held"] += 1
                    elif c["pair"] > 0:
                        counts["pair_only"] += 1
                        opportunity = True
                        examples.append(dict(session=path.parent.parent.name, **c))
                    else:
                        counts["neither"] += 1
                        counts["bounded"] += c["bound"] <= 0
                counts["drops_with_pair"] += opportunity
    return dict(counts=dict(counts), examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--switch", type=int, default=1)
    parser.add_argument("--delays", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--include-contact", action="store_true")
    args = parser.parse_args()
    if min(args.delays) < 0 or max(args.delays) > args.horizon or args.switch < 1:
        parser.error("need 0 <= delays <= horizon and positive switch time")
    exclude = () if args.include_contact else ("bull", "masochist", "lich", "vampire")
    paths = sorted(args.root.glob("20*/match-001/damage.jsonl"))
    output = review(paths, args.delays, args.horizon, args.switch, exclude)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
