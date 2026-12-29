"""Audit Bull against ordinary Pursuer breakpoints on this Danger 5 profile.

Count distinct nearby actors. Seeing HP above the ordinary maximum is
evidence of an enhanced target. Others can already be damaged. Never infer
that they were ordinary, or count changes across gaps as individual hits.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import chain, groupby
import json
from math import ceil, hypot
from pathlib import Path

from brotato_ai.domain.bull import shop_hit
from tools.launch.stack_review import records


BASE_HP = {11: 350, 17: 552, 19: 619}


def review(rows):
    rows = iter(rows)
    first = next(rows, None)
    if not first:
        raise ValueError("No wave readings")
    wave = first["wave"]
    base = BASE_HP[wave]
    damage = shop_hit(first["stats"])
    peaks, steps = {}, Counter()
    prev = {}
    faster = seen = 0
    for row in chain((first,), rows):
        if row["wave"] != wave:
            raise ValueError("Use one wave at a time")
        now = {}
        for e in row["nearby"]:
            uid = e.get("runtime_id")
            if e["id"] != "pursuer" or uid is None or uid in now:
                continue
            hp = e["hp"]
            peaks[uid] = max(hp, peaks.get(uid, 0))
            if uid in prev:
                before, left = prev[uid]
                if 0 < left - row["left"] <= 1.5 and before > hp:
                    steps[before - hp] += 1
            now[uid] = hp, row["left"]
            faster += hypot(e["vx"], e["vy"]) > row["speed"]
            seen += 1
        prev = now
    highest = max(peaks.values(), default=0)
    return dict(wave=wave, seconds=round(first["left"] - row["left"], 2),
                blast=damage, ordinary_hp=base, ordinary_steps=ceil(base/damage),
                above_ordinary=sum(h > base for h in peaks.values()), distinct=len(peaks),
                highest=highest, highest_steps=ceil(highest/damage) if peaks else None,
                faster=faster, readings=seen, common_drops=steps.most_common(5))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("match", type=Path)
    args = cli.parse_args()
    for w, group in groupby(records(args.match, "combat"), key=lambda r: r["wave"]):
        if w in BASE_HP:
            print(json.dumps(review(group)))


if __name__ == "__main__":
    main()
