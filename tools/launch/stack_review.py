"""Measure Masochist's HP exchange through each wave's last positive combat sample.

For a recorded drop with r seconds remaining, a +5 point stack contributes
.05*(r-end) seconds at base output before the observation window ends.
This is an integral of an additive modifier, not a damage or kill counter.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

from tools.launch.control_timing import adjacent, samples
from v4.live_storage import has_log, open_log

STACKS = {"stack", "double_stack", "pack_stack"}


def records(path, name):
    source = path / (name + ".jsonl")
    if has_log(source):
        with open_log(source) as stream:
            for line in stream:
                if line.endswith(b"\n") and line.strip():
                    yield json.loads(line)


def contact_ticks(event, times, controls):
    """Require unambiguous, contemporaneous reads bracketing all contacts.

    A stack plan describes the controller's objective at the contact, not
    evidence that the chosen direction caused the hit. Timer ties, missed
    acknowledgements and non-contact damage have no assigned objective.
    """
    contacts = event.get("contacts") or ()
    tick = None
    for c in contacts:
        t = c.get("time")
        if not isinstance(t, (int, float)):
            return None
        i = bisect_left(times, t)
        if i == 0 or i == len(times) or times[i] == t or times[i]-times[i-1] > 100:
            return None
        prev, cur = controls[i-1:i+1]
        if not adjacent(prev, cur) or prev["wave"] != event["wave"]:
            return None
        if tick is not None and prev["tick"] != tick:
            return None
        tick = prev["tick"]
    return tick


def exchange(start, finish, drops, labels):
    """Align health, modifier and exposure on the very same observed interval."""
    w = start["wave"]
    a, b = start["left"], finish["left"]
    if not a > b > 0:
        raise ValueError("Need two ordered in-combat observations")
    exposure, cost, count, linked, planned, plan_cost, plan_area = 0., 0., 0, 0, 0, 0., 0.
    for event in drops:
        if event["wave"] != w or not b <= event["seconds_left"] < a:
            continue
        contribution = .05 * (event["seconds_left"]-b)
        exposure += contribution
        cost += event["lost"]
        count += 1
        label = labels.get(event["tick"])
        if label is not None:
            linked += 1
            if label in STACKS:
                planned += 1
                plan_cost += event["lost"]
                plan_area += contribution
    def change(key, group=None):
        x, y = (s.get(group, {}) if group else s for s in (start, finish))
        if x.get(key) is not None and y.get(key) is not None:
            return y[key] - x[key]

    mod = change("percent_damage", "stats")
    return dict(wave=w, observed_s=round(a-b, 3), last_left_s=round(b, 3), drops=count,
                lost=cost, regained=change("hp_regained"), linked=linked,
                stack_plan=planned if linked else None, plan_loss=plan_cost if linked else None,
                plan_base_s=round(plan_area, 3) if linked else None,
                base_s=round(exposure, 3), base_s_per_hp=round(exposure/cost, 4) if cost else None,
                mean_points=round(100*exposure/(a-b), 2), modifier_delta=mod,
                residual_points=mod-5*count if mod is not None else None,
                speed_points=change("attack_speed", "stats"), kills=change("kills"))


def review(path):
    combat, damage, controls = defaultdict(list), defaultdict(list), defaultdict(list)
    if not (path / "damage.jsonl").is_file():
        raise ValueError("Missing damage log. Cannot assume zero HP losses")
    for row in records(path, "combat"):
        if row.get("left", 0) > 0:
            combat[row["wave"]].append(row)
    for row in records(path, "damage"):
        damage[row["wave"]].append(row)
    timing = path / "control-timing.jsonl"
    if timing.exists():
        for row in samples(timing):
            if row.get("read_ms") is not None:
                controls[row["wave"]].append(row)
    # Keep only decisions with a matched contact. Verify both action and
    # publication timestamp before attaching the controller's objective.
    joins = {}
    for w, batch in controls.items():
        times = [r["read_ms"] for r in batch]
        if times != sorted(times):
            continue
        by_tick = {r["tick"]: r for r in batch}
        for event in damage[w]:
            tick = contact_ticks(event, times, batch)
            if tick is not None:
                cmd = by_tick[tick]
                key = (w, tick, cmd["published_ms"], cmd["action"])
                joins.setdefault(key, []).append(event["tick"])
    labels = defaultdict(dict)
    if joins:
        for d in records(path, "decisions"):
            w = d.get("wave_number")
            key = (w, d.get("tick"), d.get("timestamp_ms"), d.get("final_action"))
            for tick in joins.get(key, ()):
                labels[w][tick] = d.get("battle_tactic")
    for w, batch in sorted(combat.items()):
        if len(batch) >= 2 and batch[0]["left"] > batch[-1]["left"]:
            yield exchange(batch[0], batch[-1], damage[w], labels[w])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=Path, help="Masochist match-001 directory")
    folder = parser.parse_args().part
    first = next(records(folder, "shop"), {})
    if first.get("build", {}).get("character_id") != "character_masochist":
        parser.error("Need a recorded Masochist shop in this match")
    writer = None
    for row in review(folder):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()

