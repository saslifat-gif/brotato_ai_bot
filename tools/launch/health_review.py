"""Separate net HP changes, recorded overlaps and possible periodic costs.

A contact time can be repeated across snapshots. Use the bridge's new
overlap groups only. A periodic candidate has no contact in the retained
window, costs one point and coincides with a timer crossing. No label
identifies the cause of a hit, healing that masked a hit, or a dodge.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import floor
from pathlib import Path

from tools.launch.stack_review import records


DRAINS = ("item_blood_donation", "item_blood_bag", "item_bloody_hand")


def healing_only(row):
    # The hurtbox reports friendly healing turret rounds too. Keep mixed
    # and unrecognized groups in the general count without assigning blame.
    contacts = row.get("contacts") or ()
    return bool(contacts) and all((c.get("id") or "").rsplit("/", 1)[-1]
                                  == "bullet_turret_healing.tscn" for c in contacts)


def possible_cost(event, items):
    if (event["lost"] != 1 or event.get("contacts")
            or not any(items.get(item) for item in DRAINS)):
        return False
    before, after = event.get("seconds_left"), event.get("after_left")
    if before is None or before <= 0:
        return False
    if after is None:
        # Older observations retained only the pre-action countdown.
        return 0 <= before-floor(before) <= .10
    return 0 < before-after <= .15 and after <= floor(before) <= before


def summarize(start, end, changes, groups):
    """Use only changes in (start tick, end tick] on the same wave."""
    def within(r):
        return (r.get("wave") == start["wave"] and r.get("tick") is not None
                and start["tick"] < r["tick"] <= end["tick"])

    items = start.get("tactic_items") or {}
    identified = set()
    contact_count = flat = heals = None
    if groups is not None:
        matched = [r for r in groups if within(r)]
        g = [r for r in matched if not healing_only(r)]
        heals = len(matched)-len(g)
        identified = {r["tick"] for r in g}
        contact_count = len(g)
        flat = sum(r["hp_before"] == r["hp_after"] and r["cap_before"] == r["cap_after"] for r in g)
    losses = [r for r in changes if within(r)]
    lost = sum(r["lost"] for r in losses)
    same_tick = sum(r["lost"] for r in losses if r["tick"] in identified)
    candidates = [r for r in losses if r["tick"] not in identified and possible_cost(r, items)]
    regained = (end["hp_regained"]-start["hp_regained"]
                if all(e.get("hp_regained") is not None for e in (start, end)) else None)
    return dict(wave=start["wave"], seconds=round(start["left"]-end["left"], 3),
                start_hp=start["hp"], end_hp=end["hp"], max_hp_change=end["max_hp"]-start["max_hp"],
                drops=len(losses), lost=lost, regained=regained, groups=contact_count,
                flat_groups=flat, healing_groups=heals, concurrent_hp=same_tick if groups is not None else None,
                periodic=len(candidates), approximate=sum(r.get("after_left") is None for r in candidates),
                other_hp=lost-same_tick-len(candidates) if groups is not None else None)


def review(path):
    config = path.parent / "config.json"
    tracked = ((path / "overlaps.jsonl").is_file() or
               (config.is_file() and json.loads(config.read_text()).get("overlap_tracking")))
    if not tracked and not (path / "damage.jsonl").exists():
        raise ValueError("No loss log or confirmation of tracking")
    combat, losses, contacts = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in records(path, "combat"):
        if r.get("left", 0) > 0:
            combat[r["wave"]].append(r)
    for r in records(path, "damage"):
        if r.get("tick") is None:
            raise ValueError("Damage history predates tick alignment")
        losses[r["wave"]].append(r)
    for r in records(path, "overlaps"):
        contacts[r["wave"]].append(r)
    for w, wave in combat.items():
        if len(wave) > 1:
            yield summarize(wave[0], wave[-1], losses[w], contacts[w] if tracked else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match", type=Path)
    for row in review(p.parse_args().match):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
