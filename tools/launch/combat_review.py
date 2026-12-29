"""Join native combat and income events to measured movement intervals."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
from math import hypot, isfinite
from pathlib import Path
import tempfile

from tools.launch.control_timing import adjacent, samples


PREFIX = "seq wave frame ms kind"
FIELDS = {
    "player": "unit",
    "spawn": "unit name",
    "projectile": "carrier carrier_name source source_name attack target target_name entry_frame",
    "hit": ("unit name amount critical dodged blocked owner source source_name origin "
            "origin_name carrier carrier_name attack hp_after burning"),
    "death": "unit name cleanup by_player owner blow source source_name x y",
    # Main.gold_spawned may report the previous material even on a failed roll.
    "drop": "item value x y cause",
    "pickup": "item value owner",
    "wallet": "balance owner",
}


def read_events(path):
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # current file may still be receiving the last batch
            for raw in json.loads(line):
                keys = (PREFIX + " " + FIELDS[raw[4]]).split()
                yield dict(zip(keys, raw, strict=True))


def landed(e):
    return e["amount"] > 0 and not e["dodged"] and not e["blocked"]


def resolve_death(death, life_hits):
    """Callback order can differ between enemy and player deaths."""
    candidates = []
    for hit in life_hits:
        hit["death"] = death["seq"]
        if (hit["frame"] != death["frame"] or hit["hp_after"] != 0
                or hit["name"] != death["name"] or hit["life"] != death["life"]):
            continue
        if death["source"] and death["source"] not in (hit["source"], hit["origin"], hit["carrier"]):
            continue
        if death["kill"] and hit["owner"] != death["owner"]:
            continue
        # On a player loss the game can supply the killer but leave the
        # blow field at zero. Still require a unique lethal hit from it.
        if hit["amount"] == death["blow"] or (
                death["name"] == "player" and death["source"] and death["blow"] == 0):
            candidates.append(hit)
    if len(candidates) == 1:
        death["fatal_hit"] = candidates[0]["seq"]
        candidates[0]["fatal"] = True


def link(events):
    """All references are per-match sequence numbers. Pool slots are reusable."""
    events = list(events)
    # One recorder revision subscribed to the end of the death signal too
    # early. In waves missing ALL brackets retain separate candidates only.
    unbracketed = {e["wave"] for e in events if e["kind"] == "spawn"}
    unbracketed -= {e["wave"] for e in events if e["kind"] == "drop" and e["cause"]}
    positions = Counter((e["wave"], e["frame"], e["x"], e["y"]) for e in events
                        if e["kind"] == "death" and e["wave"] in unbracketed)
    lives, hits, items, shots = {}, defaultdict(list), {}, {}
    by_id = {}
    previous = None
    player_deaths = {}
    for e in events:
        seq, wave, frame, kind = (e[k] for k in ("seq", "wave", "frame", "kind"))
        if seq != len(by_id) + 1:
            raise ValueError("Missing, duplicate or reordered event")
        if previous is None or previous["wave"] != wave:
            lives.clear()
            hits.clear()
            items.clear()
            shots.clear()
            previous = None
        by_id[seq] = e
        if kind in ("spawn", "player", "hit", "death"):
            unit = e["unit"]
            if (kind == "spawn" and previous and previous["kind"] == "spawn"
                    and previous["unit"] == unit and previous["frame"] == frame):
                e["life"] = previous["life"]
                e["duplicate_of"] = previous["seq"]
                previous = e
                continue
            if kind in ("spawn", "player"):
                hits.pop(unit, None)
                lives[unit] = seq
            terminal = player_deaths.get((wave, frame, unit)) if kind == "hit" else None
            if terminal and e["name"] == "player" and unit not in lives:
                e["life"] = terminal[0]["life"]
            else:
                terminal = None
                e["life"] = lives.setdefault(unit, seq)
        if kind == "projectile":
            if e["target"] in lives:
                e["target_life"] = lives[e["target"]]
            if e["source"] in lives:
                e["source_life"] = lives[e["source"]]
            shots[e["carrier"]] = e
        elif kind == "hit":
            # A weapon can reuse its projectile, and multiple weapons can share
            # an attack number. Keep the original hitbox and carrier as well.
            for key in ("source", "origin"):
                if e[key]:
                    e["attacker"], e["attacker_name"] = e[key], e[key + "_name"]
                    break
            shot = shots.get(e["carrier"])
            if (shot and e["attack"] >= 0 and shot["attack"] == e["attack"]
                    and shot["carrier_name"] == e["carrier_name"]
                    and shot["source"] and shot["source"] == e.get("attacker")):
                e["projectile"] = shot["seq"]
                shot.setdefault("impacts", []).append(seq)
                if "source_life" in shot:
                    e["attacker_life"] = shot["source_life"]
                if "target_life" in shot:
                    e["hit_observed_target"] = e["life"] == shot["target_life"]
            # A projectile may hit after its shooter died and the game
            # assigned that slot to another enemy. Do not infer its life.
            if e.get("attacker") in lives and e["carrier"] == e["attacker"]:
                e["attacker_life"] = lives[e["attacker"]]
            if landed(e):
                (terminal[1] if terminal else hits[unit]).append(e)
        elif kind == "death":
            life_hits = hits.pop(unit, [])
            lives.pop(unit, None)
            e["enemy"] = e["name"] != "player" and not e["name"].endswith("/tree.tscn")
            e["kill"] = not e["cleanup"] and e["by_player"] and e["owner"] == 0 and e["enemy"]
            if not e["cleanup"] and e["name"] == "player":
                player_deaths[wave, frame, unit] = (e, life_hits)
            elif not e["cleanup"]:
                resolve_death(e, life_hits)
        elif kind == "drop":
            death = by_id.get(e["cause"])
            adjacent_only = (wave in unbracketed and not e["cause"] and previous
                             and previous["kind"] == "death" and previous["kill"]
                             and "fatal_hit" in previous
                             and positions[wave, frame, e["x"], e["y"]] == 1)
            if adjacent_only:
                death = previous
            # Require a native death callback enclosing this spawn and an
            # exact match of both rounded world coordinates. Distance alone
            # never assigns a material to an enemy.
            if (death and death["kind"] == "death" and not death["cleanup"]
                    and death["wave"] == wave and death["frame"] == frame
                    and e["item"] and e["value"] and e["value"] > 0
                    and (e["x"], e["y"]) == (death["x"], death["y"])
                    and e["item"] not in items):
                if adjacent_only:
                    e["candidate_death"] = death["seq"]
                    death.setdefault("candidate_drops", []).append(seq)
                else:
                    e["death"] = death["seq"]
                    death.setdefault("drops", []).append(seq)
                items[e["item"]] = e
        elif kind == "pickup":
            drop = items.pop(e["item"], None)
            if drop and drop["value"] == e["value"] and drop["frame"] <= frame:
                drop["pickup"] = seq
                if "death" in drop:
                    e["drop"] = drop["seq"]
                    e["death"] = drop["death"]
                else:
                    e["candidate_drop"] = drop["seq"]
                    e["candidate_death"] = drop["candidate_death"]
        elif kind == "wallet":
            if (previous and previous["kind"] == "pickup" and previous["frame"] == frame
                    and previous["owner"] == e["owner"] == 0):
                e["pickup"] = previous["seq"]
                previous["wallet"] = seq
        previous = e
    for death, life_hits in player_deaths.values():
        resolve_death(death, life_hits)
    return by_id


def interval(row, previous):
    frames = row["next_frame"] - row["frame"]
    if (frames <= 0 or row["physics_hz"] <= 0
            or not row["frame"] <= row["accepted_frame"] <= row["next_frame"]):
        raise ValueError("Invalid control duration")
    distance = hypot(row["dx"], row["dy"])
    risk = row.get("risk")
    if risk is None or not isfinite(risk):
        level = "unknown"
    elif row["accepted_frame"] > row["frame"] and (
            not adjacent(previous, row) or previous["action"] != row["action"]):
        # Old commands still controlled part of the measured displacement.
        level = "transition"
    else:
        level = "positive" if risk > 0 else "zero"
    return dict(wave=row["wave"], tick=row["tick"], action=row["action"],
                hp=row.get("hp"), next_hp=row.get("next_hp"),
                # The legacy counter includes unowned enemy removals.
                counter_delta=(row["next_kills"] - row["kills"]
                               if row.get("next_kills") is not None and row.get("kills") is not None
                               else None),
                frame=row["frame"], next_frame=row["next_frame"],
                physics_hz=row["physics_hz"], continuous=adjacent(previous, row),
                dx=row["dx"], dy=row["dy"], wallet=row["wallet"],
                requested_risk=row.get("requested_risk"),
                motion="moving" if distance else "stationary", risk_group=level, risk=risk,
                seconds=frames/row["physics_hz"], distance=distance,
                net=row["next_wallet"]-row["wallet"], pickup_income=0, kill_income=0,
                subsequent_income=0, pickup_signals=0, payments=0, drop_value=0)


def align(events, rows):
    """Anchor to adjacent observed balances. Credit an increase exactly once."""
    spans = []
    by_wave = defaultdict(list)
    prev = None
    for row in rows:
        if prev and prev["wave"] == row["wave"] and row["frame"] < prev["next_frame"]:
            raise ValueError("Overlapping control intervals")
        span = interval(row, prev)
        spans.append(span)
        by_wave[row["wave"]].append((row, span))
        prev = row
    index = {}
    for wave, group in by_wave.items():
        watermark = all(r.get("event_seq") is not None and r.get("next_event_seq") is not None
                        for r, _ in group)
        left, right = ("event_seq", "next_event_seq") if watermark else ("published_ms", "next_ms")
        ends = [r[right] for r, _ in group]
        if any(r[left] > end or (i and r[left] < ends[i-1])
               for i, ((r, _), end) in enumerate(zip(group, ends))):
            raise ValueError("Ambiguous event boundaries")
        index[wave] = (group, ends, left, "seq" if watermark else "ms")
    balances = defaultdict(list)
    for e in events.values():
        if e["wave"] not in index:
            continue
        group, ends, left, clock = index[e["wave"]]
        i = bisect_left(ends, e[clock])
        if i == len(group):
            continue
        r, span = group[i]
        if (e[clock] <= r[left] or not r["frame"] <= e["frame"] <= r["next_frame"]):
            continue
        e["tick"] = r["tick"]
        e["motion"] = span["motion"]
        e["risk_group"] = span["risk_group"]
        if e["kind"] == "wallet" and e["owner"] == 0:
            balances[r["wave"], r["tick"]].append(e)
        if e["kind"] == "pickup" and e["owner"] == 0:
            span["pickup_signals"] += 1
        if e["kind"] == "death" and e["kill"]:
            span["kills"] = span.get("kills", 0) + 1
        if e["kind"] == "drop" and "death" in e and events[e["death"]]["kill"]:
            span["drop_value"] += e["value"]
        if e["kind"] == "hit" and e["name"] == "player" and landed(e):
            span["incoming"] = span.get("incoming", 0) + e["amount"]
    intervals = {(s["wave"], s["tick"]): s for s in spans}
    for row, span in zip(rows, spans, strict=True):
        changes = balances[row["wave"], row["tick"]]
        span["wallet_checked"] = (changes[-1]["balance"] == row["next_wallet"]
                                  if changes else span["net"] == 0)
        if not span["wallet_checked"]:
            continue
        balance = row["wallet"]
        for e in changes:
            delta = e["balance"] - balance
            balance = e["balance"]
            e["delta"] = delta
            pickup = events.get(e.get("pickup"))
            if (not pickup or pickup.get("tick") != row["tick"]
                    or delta <= 0 or delta != pickup["value"]):
                continue
            span["pickup_income"] += delta
            span["payments"] += 1
            pickup["credited"] = delta
            death = events.get(pickup.get("death"))
            if death and death["kill"]:
                span["kill_income"] += delta
                death["collected"] = death.get("collected", 0) + delta
                # Two views of one payment. The kill and collection may
                # occur under different movement and risk conditions.
                attack = events.get(death.get("fatal_hit"))
                if attack and "tick" in attack:
                    intervals[attack["wave"], attack["tick"]]["subsequent_income"] += delta
    return spans


def observed_losses(events, path):
    """Annotate isolated incoming hits with the net change across two HP observations."""
    if not path.is_file():
        return
    by_wave = defaultdict(list)
    for e in events.values():
        if e["kind"] == "hit" and e["name"] == "player" and landed(e):
            by_wave[e["wave"]].append(e)
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            d = json.loads(line)
            if not d.get("frames") or d.get("time") is None:
                continue
            start = d["frames"][-1].get("time")
            if start is None:
                continue
            inside = [e for e in by_wave[d["wave"]] if start < e["ms"] <= d["time"]]
            if len(inside) == 1:
                inside[0]["observed_hp_loss"] = d["lost"]
                inside[0]["hp_tick"] = d["tick"]


def risk_comparison(stratified):
    """Use the same mix of waves in both groups for each movement state."""
    result = []
    for motion in ("moving", "stationary"):
        weights = []
        for wave in sorted({key[0] for key in stratified}):
            pair = [stratified.get((wave, motion, risk)) for risk in ("zero", "positive")]
            if all(pair):
                weights.append((min(c["seconds"] for c in pair), pair))
        if not weights:
            continue
        total = sum(t for t, _ in weights)
        def mean_rates(i):
            return {metric + "_per_s": sum(t * pair[i][metric] / pair[i]["seconds"]
                                             for t, pair in weights) / total
                    for metric in ("net", "pickup_income", "incoming")}
        result.append(dict(motion=motion, waves=len(weights), overlap_seconds=total,
                           zero=mean_rates(0), positive=mean_rates(1)))
    return result


def summarize(events, spans):
    totals, waves = Counter(), defaultdict(Counter)
    pairs = defaultdict(Counter)
    losses = []
    for e in events.values():
        kind = e["kind"]
        w = waves[e["wave"]]
        if kind == "projectile":
            w["observed_projectiles"] += 1
            w["observed_targets"] += int(bool(e["target"]))
            w["projectiles_with_matched_impacts"] += int(bool(e.get("impacts")))
        elif kind == "hit":
            source = e.get("attacker_name") or "unknown"
            edge = pairs[source, e["name"]]
            edge["contacts"] += 1
            w["hit_signals"] += 1
            if not landed(e):
                w["dodged"] += int(e["dodged"])
                w["blocked"] += int(e["blocked"])
                continue
            w["damage_events"] += 1
            w["with_attacker"] += int(bool(e.get("attacker")))
            edge["reported_damage"] += e["amount"]
            edge["hits"] += 1
            if e.get("death") and events[e["death"]]["kill"]:
                edge["hits_on_killed_targets"] += 1
                edge["damage_on_killed_targets"] += e["amount"]
            if e["name"] == "player":
                w["incoming"] += e["amount"]
                if "observed_hp_loss" in e:
                    w["observed_hp_loss"] += e["observed_hp_loss"]
                    edge["observed_hp_loss"] += e["observed_hp_loss"]
        elif kind == "death" and e["cleanup"]:
            w["cleanup_excluded"] += 1
        elif kind == "death" and e["name"] == "player":
            hit = events.get(e.get("fatal_hit"), {})
            losses.append(dict(wave=e["wave"], death=e["seq"], hit=hit.get("seq"),
                               attacker=hit.get("attacker_name") or e["source_name"] or "unknown",
                               carrier=hit.get("carrier_name"), damage=hit.get("amount"),
                               observed_hp_loss=hit.get("observed_hp_loss")))
        elif kind == "death" and e["enemy"] and not e["kill"]:
            w["uncredited_deaths"] += 1
            w["unowned_zero_blow"] += int(e["owner"] == -1 and e["blow"] == 0)
        elif kind == "death" and e["kill"]:
            w["kills"] += 1
            w["linked_kills"] += int("fatal_hit" in e)
            w["kills_with_drops"] += int(bool(e.get("drops")))
            w["drop_value"] += sum(events[k]["value"] for k in e.get("drops", ()))
            w["kill_income"] += e.get("collected", 0)
            w["fully_linked_income"] += e.get("collected", 0) if "fatal_hit" in e else 0
            hit = events.get(e.get("fatal_hit"), {})
            edge = pairs[hit.get("attacker_name") or "unknown", e["name"]]
            edge["kills"] += 1
            edge["drops"] += len(e.get("drops", ()))
            edge["collected"] += e.get("collected", 0)
        elif kind == "drop":
            w["spawn_signals"] += 1
            w["verified_drops"] += int("death" in e)
            if "candidate_death" in e:
                w["candidate_drops"] += 1
                w["candidate_value"] += e["value"]
        elif kind == "pickup" and e["owner"] == 0:
            w["pickups"] += 1
            w["linked_pickups"] += int("drop" in e)
            w["paid_pickups"] += int("credited" in e)
            w["pickup_income"] += e.get("credited", 0)
            if "candidate_drop" in e:
                w["candidate_income"] += e.get("credited", 0)
    groups = defaultdict(Counter)
    stratified = defaultdict(Counter)
    for s in spans:
        key = (s["motion"], s["risk_group"])
        for acc in (groups[key], stratified[(s["wave"], *key)]):
            for metric in ("seconds", "distance", "net", "pickup_income", "kill_income",
                           "subsequent_income", "kills", "incoming", "drop_value"):
                acc[metric] += s.get(metric, 0)
        waves[s["wave"]]["net"] += s["net"]
        waves[s["wave"]]["seconds"] += s["seconds"]
        waves[s["wave"]]["wallet_mismatches"] += int(not s["wallet_checked"])
        if s["counter_delta"] is not None:
            waves[s["wave"]]["counter_delta"] += s["counter_delta"]
            waves[s["wave"]]["aligned_player_kills"] += s.get("kills", 0)
    for wave in waves.values():
        wave["other_net"] = wave["net"] - wave["pickup_income"]
        totals.update(wave)
    def rates(c):
        return dict(c, net_per_s=c["net"]/c["seconds"], pickup_per_s=c["pickup_income"]/c["seconds"],
                    incoming_per_s=c["incoming"]/c["seconds"])
    return dict(totals=dict(totals), waves=dict(waves), player_deaths=losses,
                wave_adjusted_risk=risk_comparison(stratified),
                pairs=[dict(attacker=a, target=t, **c) for (a,t),c in sorted(pairs.items())],
                movement=[dict(motion=m, risk=r, **rates(c)) for (m,r),c in sorted(groups.items())],
                by_wave=[dict(wave=w, motion=m, risk=r, **rates(c))
                         for (w,m,r),c in sorted(stratified.items())])


def review(match, *, save=False, wave=None):
    events = link(read_events(match / "combat-events.jsonl"))
    rows = list(samples(match / "control-timing.jsonl"))
    if wave is not None:
        if save:
            raise ValueError("A wave view cannot overwrite the full match")
        events = {k: e for k, e in events.items() if e["wave"] == wave}
        rows = [r for r in rows if r["wave"] == wave]
        if not rows and not events:
            raise ValueError("No observations for that wave")
    spans = align(events, rows)
    observed_losses(events, match / "damage.jsonl")
    result = summarize(events, spans)
    result["session"] = match.parent.name
    result["alignment"] = ("sequence" if rows and all(r.get("event_seq") is not None
                           and r.get("next_event_seq") is not None for r in rows) else "clock")
    result["last_event"] = max(events, default=0)
    result["last_control_tick"] = rows[-1]["tick"] if rows else None
    session = match.parent / "session.json"
    result["outcome"] = json.loads(session.read_bytes())["state"] if session.exists() else "unknown"
    if save:
        # Private training labels only. Never write future outcomes into the actor input.
        with tempfile.NamedTemporaryFile(dir=match, delete=False) as tmp:
            with gzip.open(tmp, "wt", compresslevel=1, encoding="utf8") as out:
                for record in events.values():
                    print(json.dumps(record, separators=(",", ":")), file=out)
                for span in spans:
                    print(json.dumps(dict(kind="movement", **span), separators=(",", ":")), file=out)
        Path(tmp.name).replace(match / "combat-links.jsonl.gz")
        with tempfile.NamedTemporaryFile(dir=match, mode="w", delete=False) as tmp:
            json.dump(result, tmp, indent=2, allow_nan=False)
        Path(tmp.name).replace(match / "combat-review.json")
    return result


def income_windows(match, ticks, seconds):
    """Use complete physics intervals only. No interpolated pickup or death events."""
    with gzip.open(match / "combat-links.jsonl.gz", "rt") as stream:
        spans = [r for r in map(json.loads, stream) if r["kind"] == "movement"]
    positions = {s["tick"]: i for i, s in enumerate(spans)}
    for tick in ticks:
        if tick not in positions:
            continue
        i = positions[tick]
        start = spans[i]
        end = start["frame"] + seconds * 60
        frame = start["frame"]
        net = collected = kills = generated = 0
        while i < len(spans):
            s = spans[i]
            if (s["wave"] != start["wave"] or s["frame"] != frame or s["next_frame"] > end
                    or s["physics_hz"] != 60 or (s is not start and not s["continuous"])
                    or not s["wallet_checked"] or s["pickup_signals"] != s["payments"]
                    or s["wallet"] != start["wallet"] + net):
                break
            net += s["net"]
            collected += s["pickup_income"]
            kills += s.get("kills", 0)
            generated += s["drop_value"]
            frame = s["next_frame"]
            if frame == end:
                yield tick, (kills, collected, net - collected, generated)
                break
            i += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--wave", type=int)
    args = parser.parse_args()
    try:
        result = review(args.match, save=args.save, wave=args.wave)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    t = Counter(result["totals"])
    scope = f"wave {args.wave}" if args.wave is not None else "all recorded waves"
    print(f"{result['session']}   {result['outcome']}   {scope}   {t['seconds']:.1f} s of movement observations")
    print(f"Damage events with attacker {t['with_attacker']}/{t['damage_events']}   "
          f"Enemy deaths without player credit {t['uncredited_deaths']}   Cleanup excluded {t['cleanup_excluded']}")
    if t['observed_projectiles']:
        print(f"Observed projectiles {t['observed_projectiles']}   With targets {t['observed_targets']}   "
              f"With linked impacts {t['projectiles_with_matched_impacts']}")
    missing = t["candidate_drops"] and not t["verified_drops"]
    drops = ("Direct drop attribution unavailable" if missing else
             f"Kills with verified drops {t['kills_with_drops']}   Tracked drop value {t['drop_value']}")
    traced = "unavailable" if missing else t["fully_linked_income"]
    print(f"Linked killing blows {t['linked_kills']}/{t['kills']}   {drops}")
    print(f"Wallet change {t['net']:+}   Confirmed pickup income {t['pickup_income']}   "
          f"Traced through killing blow {traced}   Other net {t['other_net']:+}")
    if t['candidate_drops']:
        print(f"Unverified same-frame matches {t['candidate_drops']}   "
              f"Drop value {t['candidate_value']}   Collected {t['candidate_income']}   Excluded from kill credit")
    print(f"Pickups with verified payment {t['paid_pickups']}/{t['pickups']}   "
          f"Wallet mismatches {t['wallet_mismatches']}   Alignment {result['alignment']}")
    for loss in result["player_deaths"]:
        print(f"Fatal hit in wave {loss['wave']}   {loss['attacker']} to player   "
              f"Reported damage {loss['damage']}   Observed HP loss {loss['observed_hp_loss']}")
    print("Attacker                       Target                   Hits   Damage   Kills   Drops   Collected")
    for p in result["pairs"]:
        print(f"{p['attacker'].split('/')[-1]:30} {p['target'].split('/')[-1]:24} "
              f"{p.get('hits',0):4} {p.get('reported_damage',0):8} {p.get('kills',0):7} "
              f"{p.get('drops',0):7} {p.get('collected',0):11}")
    print("Motion       Risk         Seconds   Net/s   Pickup/s   Damage/s")
    for r in result["movement"]:
        print(f"{r['motion']:12} {r['risk']:12} {r['seconds']:6.1f} "
              f"{r['net_per_s']:7.2f} {r['pickup_per_s']:10.2f} {r['incoming_per_s']:10.2f}")
    for r in result["wave_adjusted_risk"]:
        if r["waves"] > 1:
            print(f"Same wave mix while {r['motion']}   {r['waves']} waves   Zero vs positive risk   "
                  f"Net/s {r['zero']['net_per_s']:.2f} vs {r['positive']['net_per_s']:.2f}   "
                  f"Damage/s {r['zero']['incoming_per_s']:.2f} vs {r['positive']['incoming_per_s']:.2f}")
    print("Pickup income is included in net. Risk is the applied action score. "
          "Transition intervals include a command change or gap.")


if __name__ == "__main__":
    main()
