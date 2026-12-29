"""Retrospective wave metrics from verified Danger 5 games on the fresh profile.

Print CSV to stdout. The reader never opens a game client, guesses an absent
measurement, or attributes a kill to the player based on post-timer cleanup.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from math import hypot
from pathlib import Path
from statistics import median
import sys

from brotato_ai.control.battle_tactics import ready_by
from v4.d5_loadout import LABEL
from v4.fresh_progress import history
from v4.live_storage import has_log, open_log


def rows(parts, name):
    for part in parts:
        path = part / (name + ".jsonl")
        if path.is_file():
            with path.open("rb") as source:
                for raw in source:
                    if raw.strip():
                        yield json.loads(raw)


def tactics(parts, *, sampled_inputs=None):
    counts, decisions = defaultdict(Counter), Counter()
    held, changed = Counter(), Counter()
    for part in parts:
        path = part / "decisions.jsonl"
        if not has_log(path):
            continue
        with open_log(path) as source:
            for raw in source:
                if not raw.strip():
                    continue
                if b'"battle_tactic"' not in raw:
                    # Each section comes from one version of the controller.
                    break
                record = json.loads(raw)
                wave = record["wave_number"]
                decisions[wave] += 1
                if "final_action" in record:
                    held[wave] += int(record["final_action"] == 0)
                    if sampled_inputs is not None and (wave, record.get("tick")) in sampled_inputs:
                        sampled_inputs[wave, record["tick"]] = record["final_action"]
                if "override" in record:
                    changed[wave] += int(record["override"])
                if record["battle_tactic"]:
                    counts[wave][record["battle_tactic"]] += 1
    return counts, decisions, held, changed


def contact_group(event):
    """Count visible bodies near the impact just before a recorded hit."""
    contacts = event.get("contacts") or ()
    if len(contacts) != 1:
        return None
    t, pos = contacts[0].get("time"), contacts[0].get("position")
    if not pos or not isinstance(t, (int, float)):
        return None
    frame = max((f for f in event.get("frames", ()) if f.get("time") is not None
                 and 0 < t-f["time"] <= 100), key=lambda f: f["time"], default=None)
    if not frame or not frame.get("enemies"):
        return None
    return sum(hypot(e["position"]["x"]-pos["x"], e["position"]["y"]-pos["y"]) <= 150
               for e in frame["enemies"] if e.get("position"))


def opening_damage(samples):
    """Change in the displayed damage modifier in the first sampled 10 s."""
    points = [(r["left"], r["stats"]["percent_damage"]) for r in samples
              if (r.get("stats") or {}).get("percent_damage") is not None]
    if not points:
        return None
    start, base = points[0]
    window = [(t, v) for t, v in points if 0 <= start-t <= 10]
    if start-window[-1][0] < 7:
        return None
    return max(v for _, v in window) - base


def fire_windows(samples, inputs):
    """Join exact control ticks. Input 0 means stop, not a confirmed shot."""
    ready = stopped = cooling = moving = long_gap = moving_long = 0
    for s in samples:
        action = inputs.get((s["wave"], s.get("tick")))
        kit, gap = s.get("weapons") or (), s.get("nearest")
        if (action is None or gap is None or not kit
                or any(not isinstance(g.get("ready"), bool) or not g.get("range") for g in kit)):
            continue
        if any(g["ready"] and gap <= g["range"] for g in kit):
            ready += 1
            stopped += int(action == 0)
        elif not any(g["ready"] for g in kit) and gap <= max(g["range"] for g in kit):
            cooling += 1
            moving += int(action != 0)
            if all((g.get("cooldown_seconds") or 0) > .21 for g in kit):
                long_gap += 1
                moving_long += int(action != 0)
    return dict(ready_stop=stopped if ready else None, ready_target=ready or None,
                long_cooldown_move=moving_long if long_gap else None, long_cooldown_target=long_gap or None,
                cooldown_move=moving if cooling else None, cooling_target=cooling or None)


def sampled_controls(parts):
    return {(s["wave"], s["tick"]): None for s in rows(parts, "combat")
            if s.get("tick") is not None and s.get("left", 0) > 0}


def movement(samples):
    """Measure observed spacing, independently of the tactical labels.

    Only use samples with a visible target when estimating reach. This
    geometric count does not establish that an attack was ready or hit.
    """
    gaps, reach, ready_reach, margins = [], [], [], []
    for row in samples:
        gap = row.get("nearest")
        weapons = row.get("weapons") or ()
        if gap is not None:
            gaps.append(gap)
            ranges = [w["range"] for w in weapons if (w.get("range") or 0) > 0]
            if ranges:
                reach.append(gap <= max(ranges))
            ready = [w["range"] for w in weapons if (w.get("range") or 0) > 0
                     and ready_by(w, .15)]
            if ready:
                ready_reach.append(gap <= max(ready))
        if row.get("width") and row.get("height"):
            margins.append(min(row["x"], row["width"]-row["x"], row["y"], row["height"]-row["y"]))
    def typical(key):
        distances = [r[key] for r in samples if r.get(key) is not None]
        return round(median(distances), 1) if distances else None

    hp = [r for r in samples if r.get("hp") is not None and r.get("max_hp")]
    return dict(combat_samples=len(samples) or None,
                samples_at_full_hp=sum(r["hp"] == r["max_hp"] for r in hp) if hp else None,
                minimum_sample_hp=min((r["hp"] for r in hp), default=None),
                median_enemy_gap=round(median(gaps), 1) if gaps else None,
                median_turret_gap=typical("nearest_turret"), median_tree_gap=typical("nearest_tree"),
                median_wall_gap=round(median(margins), 1) if margins else None,
                samples_in_reach=sum(reach) if reach else None, samples_with_target=len(reach) or None,
                ready_samples=len(ready_reach) or None,
                ready_in_reach=sum(ready_reach) if ready_reach else None)


def difference(after, before):
    return None if after is None or before is None else after - before


def measure(parts, info, *, motion=None, sampled_inputs=None):
    """Keep income, the pre-timer game counter and elite outcomes separate."""
    starts, closing, shops, departures, encounters = {}, {}, {}, {}, {}
    hits, lost = Counter(), Counter()
    for row in rows(parts, "waves"):
        if row["outcome"] == "training":
            starts.setdefault(row["wave"], row)
    for row in rows(parts, "closing"):
        w = row["wave"]
        if 0 < row["seconds_left"] < closing.get(w, {}).get("seconds_left", 1.01):
            closing[w] = row
    for row in rows(parts, "shop"):
        w = row["wave"]["number"]
        shops.setdefault(w, row["counters"])
        if row["selected_role"] == "next_wave":
            departures[w] = row["counters"]["materials"]
    for row in rows(parts, "encounters"):
        encounters.setdefault(row["wave"], row)
    grouped, known = Counter(), Counter()
    for event in rows(parts, "damage"):
        hits[event["wave"]] += 1
        lost[event["wave"]] += event["lost"]
        if info["character"] == "character_bull":
            size = contact_group(event)
            if size is not None:
                grouped[event["wave"]] += int(size >= 2)
                known[event["wave"]] += 1
    samples = defaultdict(list)
    for sample in rows(parts, "combat"):
        if sample["left"] > 0:
            samples[sample["wave"]].append(sample)
    if motion is None:
        if info["character"] == "character_soldier":
            sampled_inputs = sampled_controls(parts)
        motion = tactics(parts, sampled_inputs=sampled_inputs)
    by_wave, decisions, held, changed = motion
    if sorted(starts) != list(range(1, info["wave"] + 1)):
        raise ValueError(f"Missing waves in {info['session']}")
    for w, start in sorted(starts.items()):
        end = closing.get(w, {})
        # Death is a partial sample, even during the last second.
        died = info["result"] == "death" and w == info["wave"]
        if died:
            end = {}
        shop = shops.get(w, {})
        fight = encounters.get(w, {})
        previous = encounters.get(w-1, {})
        elite = w in fight.get("elite_waves", ())
        finished = difference(fight.get("elites_killed"), previous.get("elites_killed")) if elite else None
        after = shop.get("materials")
        wallet = start.get("materials")
        tracked = "hp_drops" in start
        covered = decisions.get(w)
        dmg = fight.get("weapon_damage", [])
        attack = sum(int(n) for n in dmg) if dmg and all(str(n).isdigit() for n in dmg) else None
        yield dict(
            session=info["session"], character=LABEL[info["character"]], result=info["result"],
            wave=w, died=int(died), entry_hp=start.get("hp"), entry_cap=start.get("max_hp"),
            hp_drops=hits[w] if tracked else None, observed_loss=lost[w] if tracked else None,
            pre_timer_hp_regained=end.get("hp_regained"),
            grouped_contacts=grouped[w] if known[w] else None, measured_contacts=known[w] or None,
            opening_damage_gain=opening_damage(samples[w]) if info["character"] == "character_masochist" else None,
            **fire_windows(samples[w], sampled_inputs or {}),
            seconds_left=end.get("seconds_left"), combat_kills=end.get("combat_kills"),
            visible_enemies=end.get("visible_enemies"), visible_drops=end.get("visible_drops"),
            # Same tick as the wallet. An enemy may be awaiting removal
            # after its death signal. Between-tick spawns can go unseen.
            roster_count=end.get("roster_count"), peak_roster=end.get("peak_roster"),
            pending_removal=end.get("pending_removal"),
            peak_before_death_signal=end.get("peak_before_death_signal"),
            observed_arrivals=end.get("observed_arrivals"),
            entry_wallet=wallet, pre_timer_gain=difference(end.get("materials"), wallet),
            bag_after_wave=fight.get("bag_after_wave"), total_bonus_gold=fight.get("total_bonus_gold"),
            character_counter=fight.get("character_counter"),
            character_delta=difference(fight.get("character_counter"), previous.get("character_counter")),
            lootworm_counter=(fight.get("item_counters") or {}).get("item_lootworm"),
            first_menu_wallet=after, gain_through_first_menu=difference(after, wallet),
            leaving_shop=departures.get(w), weapon_damage=attack,
            elite_wave=int(elite) if fight else None, defeated_elite=finished,
            horde=int(w in fight.get("hordes", ())) if fight else None,
            decisions=covered, stop_inputs=held.get(w), changed_inputs=changed.get(w),
            **movement(samples[w]), tactic_inputs=sum(by_wave[w].values()) if covered else None,
            tactics=" ".join(f"{k}={v}" for k, v in by_wave[w].most_common()))


def checkpoints(latest):
    """Join interrupted sections using the verified chain, with one result per match."""
    parts = []
    for folder, config, _ in reversed(list(history(latest))):
        if config.get("new_match", True):
            parts = []
        parts.append(folder / "match-001")
        summary = folder / "verified-game.json"
        if config.get("danger") != 5 or not summary.exists():
            continue
        info = json.loads(summary.read_bytes())
        if (info["session"] != folder.name or info["character"] != config["character"]
                or info["danger"] != 5 or info["result"] not in ("victory", "death")):
            raise ValueError(f"Unexpected game summary in {folder.name}")
        yield list(parts), info, config


def verified_games(latest):
    for parts, info, _ in checkpoints(latest):
        yield from measure(parts, info)


def verified_checkpoint():
    base = Path(__file__).resolve().parents[2] / "models/live-linux"
    key = (base / "verified").read_text().strip()
    if not key or Path(key).name != key or key.startswith("."):
        raise ValueError("Select a verified checkpoint")
    return base / key


def main():
    writer = None
    for row in verified_games(verified_checkpoint()):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
