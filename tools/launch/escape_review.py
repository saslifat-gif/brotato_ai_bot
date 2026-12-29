"""Audit possible outgoing headings in the short history before an HP loss.

Include the rectangular arena walls. Compare recorded velocities, tracking
for follow-target bodies and expanding disks for the recorded subset only.
A feasible course in these snapshots is not proof the loss was avoidable.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from brotato_ai.control.stop_window import sweep_exits
from brotato_ai.control.trades import hit_price
from brotato_ai.domain.actions import ACTION_VECTORS
from tools.launch.delay_replay import xy

DIRECTIONS = np.array(list(ACTION_VECTORS.values()))


def single_crossings(gaps, delays, mobile, eligible, *, follow, tail=6, span=9):
    """Identify mobile headings crossing one body with a clear exit.

    For each delay, allow one contiguous overlap up to 'span' steps,
    followed by at least 'tail' clear steps. Require the *same* body
    across delays. This is geometric exposure, not a guarantee that
    the engine will charge just one hit.
    """
    if min(tail, span) < 1 or follow <= tail or gaps.shape[:3] != (len(delays), 1, 8):
        raise ValueError("invalid crossing horizon or shape")
    history = gaps[:, 0] <= 0
    touched = history.any(axis=(0, 2))
    allowed = np.asarray(mobile) & (touched.sum(axis=1) == 1)
    allowed &= (touched & np.asarray(eligible, dtype=bool)).any(axis=1)
    contact = history.any(axis=3)
    begins = contact & ~np.pad(contact[:, :, :-1], ((0, 0), (0, 0), (1, 0)))
    allowed &= (begins.sum(axis=2) <= 1).all(axis=0)
    allowed &= (contact.sum(axis=2) <= span).all(axis=0)
    for i, d in enumerate(delays):
        allowed &= ~contact[i, :, d+follow-tail:d+follow].any(axis=1)
    return {int(i+1): int(touched[i].argmax()) for i in np.flatnonzero(allowed)}


def assess(event, index, *, delays=(0, 1, 2, 3), follow=9, hz=60., armor=None):
    """Evaluate all eight headings for the same duration after the turn.

    Require at least 75% of free travel for every delay, so pressing into
    the wall does not count as another exit. This is a descriptive cutoff.
    Only evaluate motions when the prior input is logged.
    """
    frames = event["frames"]
    if not 1 <= index < len(frames):
        return None
    prior = frames[index-1].get("action")
    frame = frames[index]
    p = frame.get("player") or {}
    speed, arena = event.get("speed"), event.get("arena") or {}
    if (not p.get("position") or not p.get("radius") or prior not in ACTION_VECTORS
            or not speed or not arena.get("width") or not arena.get("height")):
        return None
    origin = xy(p["position"])
    extent = np.array([arena["width"], arena["height"]])
    inset = (24., 36., 12.) if p["radius"] == 21 else (p["radius"],)*3
    side, top, bottom = inset
    lo, hi = np.array([side, top]), extent-(side, bottom)
    if (origin < lo-.05).any() or (origin > hi+.05).any():
        return None
    actors = [a for a in (frame.get("enemies") or []) + (frame.get("projectiles") or [])
              if a.get("hostile", True) and a.get("position") and a.get("velocity")
              and a.get("radius") and a.get("id") not in
              {"playerprojectiles", "enemyprojectiles", "projectiles"}]
    if not actors:
        return None
    centers = np.array([xy(a["position"]) for a in actors])
    velocity = np.array([xy(a["velocity"]) for a in actors])
    radii = np.array([p["radius"]+a["radius"] for a in actors])
    turns = ["follow_target" in str(a.get("movement_type")) and not a.get("is_charging")
             for a in actors]
    room = np.minimum(origin-lo, hi-origin)
    step = speed/hz
    starts = np.clip(origin + np.array(delays)[:, None]*step*DIRECTIONS[prior], lo, hi)
    ends = np.clip(starts[:, None] + follow*step*DIRECTIONS[None, 1:], lo, hi)
    advance = np.linalg.norm(ends-starts[:, None], axis=2)
    mobile = advance.min(axis=0) >= .75 * follow * step
    current = frame.get("action")
    result = dict(wave=event["wave"], tick=frame["tick"], action=current,
                  min_room=round(float(room.min()), 2), max_room=round(float(room.max()), 2),
                  corner=bool(room.max() <= .49*speed), mobile=int(mobile.sum()),
                  overlap=bool(np.any(np.linalg.norm(centers-origin, axis=1) <= radii)),
                  warnings=len(frame.get("warnings") or ()), bodies=len(actors))
    for model in ("linear", "pursuit", "disk"):
        audit = armor is not None and model == "pursuit"
        clear = sweep_exits(origin, extent, speed, prior, 0, centers, velocity, radii, turns,
                            delays=delays, holds=(0,), follow=follow, hz=hz, model=model, inset=inset,
                            per_step=audit)
        if audit:
            costs = [hit_price(a, armor) for a in actors]
            eligible = [a in frame.get("enemies", ()) and not a.get("is_charging")
                        and not a.get("is_boss") and not a.get("is_elite") and not a.get("is_attacking")
                        and cost > 0 for a, cost in zip(actors, costs)]
            crossing = single_crossings(clear, delays, mobile, eligible, follow=follow)
            result["crossings"] = {i: costs[j] for i, j in crossing.items()}
            result["available_hp"] = p.get("health")
            clear = clear.min(axis=(-2, -1))
        margin = clear.min(axis=(0, 1))
        result[model] = [int(i+1) for i in np.flatnonzero(mobile & (margin > 0))]
    return result


def review(events, **options):
    """Deduplicate consecutive hit histories by wave and observation tick."""
    seen = set()
    for event in events:
        for index in range(1, len(event["frames"])):
            frame = event["frames"][index]
            key = event["wave"], frame["tick"]
            if key in seen:
                continue
            seen.add(key)
            row = assess(event, index, **options)
            if row is not None:
                yield row


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts["samples"] += 1
        counts["corner"] += row["corner"]
        counts["warnings"] += bool(row["warnings"])
        counts["overlap"] += row["overlap"]
        for model in ("linear", "pursuit", "disk"):
            counts[model] += bool(row[model])
            counts[model+"_other"] += bool(row[model]) and row["action"] not in row[model]
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match", type=Path)
    p.add_argument("--wave", type=int)
    p.add_argument("--follow", type=int, default=9, help="physics steps after the turn")
    p.add_argument("--details", action="store_true")
    p.add_argument("--armor", type=int, help="Price one-body crossings using this wave's armor")
    args = p.parse_args()
    path = args.match / "damage.jsonl"
    with path.open() as f:
        events = (json.loads(line) for line in f if line.endswith("\n"))
        rows = list(review((e for e in events if args.wave is None or e["wave"] == args.wave),
                           follow=args.follow, armor=args.armor))
    if args.details:
        for row in rows:
            print(json.dumps(row))
    print(json.dumps(dict(steps=args.follow, **summarize(rows))))


if __name__ == "__main__":
    main()
