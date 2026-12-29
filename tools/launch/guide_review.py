"""Print observed loadouts and movement for verified, guide-based D5 runs."""
from __future__ import annotations

from collections import Counter
import json
from statistics import median

from brotato_ai.ui.build_guides import record
from brotato_ai.ui.roster import family
from tools.launch.tactic_review import checkpoints, measure, rows, sampled_controls, tactics, verified_checkpoint
from v4.d5_loadout import LABEL


def gear_text(weapons):
    if not weapons:
        return "Unarmed"
    names = []
    for key, count in sorted(Counter(weapons).items()):
        tier = ("I", "II", "III", "IV")[int(key[-1])-1]
        names.append(f"{count}× {family(key).replace('_', ' ').title()} {tier}")
    return ", ".join(names)


def inventory(parts):
    """Use the last shop before each wave. A death has no final shop."""
    loads = {}
    opening = parts[0] / "opening.json"
    if opening.is_file():
        loads[1] = (json.loads(opening.read_bytes())["weapon"], [])
    for r in rows(parts, "shop"):
        if r["selected_role"] != "next_wave":
            continue
        data = r["build"]
        loads[r["wave"]["number"]+1] = (
            [i["id"] for i in data["weapons"]],
            [i["id"].removeprefix("item_") for i in data["items"] if i["id"].startswith("item_")])
    return loads


def item_text(names):
    return ", ".join(i.replace("_", " ").title() + (f" ×{n}" if n > 1 else "")
                     for i, n in sorted(Counter(names).items())) or "—"


def attack_observations(parts, info):
    """Use the first reading of the last wave and completed passes only."""
    entry = next((r for r in rows(parts, "combat") if r["wave"] == info["wave"]), {})
    stats = entry.get("stats") or {}
    passes = Counter(r["kind"] for r in rows(parts, "near-misses"))
    dmg = []
    for row in rows(parts, "encounters"):
        values = row.get("weapon_damage", [])
        if values and all(str(n).isdigit() for n in values):
            dmg.append((sum(map(int, values)), row["wave"]))
    power = " / ".join(f"{stats.get(k,0):g}%" for k in ("percent_damage", "attack_speed", "crit_chance"))
    health = (f"{entry['max_hp']:g} / {stats.get('armor',0):g} / {stats.get('dodge',0):g}%"
              if entry.get("max_hp") else "—")
    peak = f"{max(dmg)[0]:,} on wave {max(dmg)[1]}" if dmg else "—"
    return [power if stats else "—", health, peak, str(passes["projectile"]), str(passes["charge"])]


def attack_results(metrics):
    """Separate completed waves, HP-loss events and observed economy."""
    complete = [row for row in metrics if not row["died"]]
    prefix = 0
    for row in complete:
        if row["hp_drops"] != 0 or row["wave"] != prefix+1:
            break
        prefix += 1
    covered = bool(metrics) and all(row["hp_drops"] is not None for row in metrics)
    early = [row["pre_timer_gain"] for row in complete if row["wave"] <= 10]
    elites = [r["defeated_elite"] for r in complete if r["elite_wave"]]
    return [str(prefix) if covered else "—",
            str(sum(r["hp_drops"] for r in metrics)) if covered else "—",
            f"{sum(early):,}" if len(early) == 10 and None not in early else "—",
            f"{sum(elites)}/{len(elites)}" if elites and None not in elites else "—"]


MECHANICS = {"character_bull", "character_masochist", "character_lich", "character_soldier"}


def mechanic_results(character, metrics):
    """Compare equal phases and keep unmeasured quantities blank."""
    for lo, hi in ((1, 10), (11, 19)):
        part = [r for r in metrics if lo <= r["wave"] <= hi and not r["died"]]
        if not part:
            continue

        def total(key):
            return (f"{sum(r[key] for r in part):,.0f}" if all(r.get(key) is not None for r in part)
                    else "—")

        def ratio(n, d):
            known = [r for r in part if r.get(d) and r.get(n) is not None]
            return (f"{sum(r[n] for r in known)}/{sum(r[d] for r in known)}" if known else "—")

        if character == "character_bull":
            tactic = "Grouped contacts " + ratio("grouped_contacts", "measured_contacts")
        elif character == "character_masochist":
            gains = [r["opening_damage_gain"] for r in part if r.get("opening_damage_gain") is not None]
            tactic = (f"Opening damage {median(gains):+g} pts across {len(gains)} waves" if gains else "—")
        elif character == "character_lich":
            tactic = "—"
            observed = [r for r in part if r.get("combat_samples") and r.get("samples_at_full_hp") is not None]
            if observed:
                n = sum(r["combat_samples"] for r in observed)
                tactic = f"Injured samples {n-sum(r['samples_at_full_hp'] for r in observed)}/{n}"
        else:
            tactic = ("Moved on long cooldown " + ratio("long_cooldown_move", "long_cooldown_target")
                      + ", stopped when ready " + ratio("ready_stop", "ready_target"))
        waves = str(part[0]["wave"]) if len(part) == 1 else f"{part[0]['wave']}–{part[-1]['wave']}"
        yield [waves, tactic, total("observed_loss"),
               total("pre_timer_hp_regained"), total("pre_timer_gain")]


def observed(parts, info, guide, *, motion=None):
    loads = inventory(parts)
    gear, items = loads.get(info["wave"], (None, []))
    core = item_text(i for i in items if i in guide["core"])
    avoid = item_text(i for i in items if i in guide["avoid"])
    counts, decisions, held, _ = tactics(parts) if motion is None else motion
    actions = Counter()
    for values in counts.values():
        actions.update(values)
    gaps, posts, pets = [], [], []
    for s in rows(parts, "combat"):
        if s["left"] <= 0:
            continue
        if s.get("nearest") is not None:
            gaps.append(s["nearest"])
        if s.get("nearest_turret") is not None:
            posts.append(s["nearest_turret"])
        if s.get("aura_pets"):
            pets.append(min(p["distance"] for p in s["aura_pets"]))
    style = ", ".join(f"{k.replace('_',' ')} {v}" for k, v in actions.most_common(4)) or "—"
    movement = []
    if decisions:
        movement.append(f"{sum(held.values())/sum(decisions.values()):.1%} stationary inputs")
    for title, distances in (("enemy",gaps), ("turret",posts), ("support pet", pets)):
        if distances:
            movement.append(f"{round(median(distances))} px to {title}")
    first = next((w for w, (kit, _) in sorted(loads.items()) if len(kit) >= 6 and
                  all(family(x) in guide["weapons"] for x in kit)), None)
    equipment = gear_text(gear) if gear is not None else "Missing shop"
    opening = gear_text(loads[1][0]) if 1 in loads else "Unavailable"
    return [opening, str(first or "—"), equipment, core, avoid, style, ", ".join(movement) or "—"]


def report(data):
    print("# Character guides and recorded movement\n")
    print("[Verified results](./fresh-progress.md) · [Wave measurements](./strategy-waves.csv)\n")
    print("Each character links to the selected build. For the Slingshot opening requested by "
          "Lifat, the Streamer link goes to the character index. Each result links to the verified checkpoint. "
          "The first two attempts were recorded before guide snapshots were added. Their item lists "
          "are compared with the reviewed guides. Earlier games are excluded.\n")
    print("The six-weapon column shows the first wave entered with at least six weapons from the "
          "guide, including its alternatives. It does not require the exact tier mix. The final "
          "loadout and featured items were observed on departure from the last shop. A dash "
          "indicates no match or no observation.\n")
    print("| Guide | Result | Opening | Six weapons by wave | Last equipment | Featured items | Items to avoid held |")
    print("|---|---|---|---:|---|---|---|")
    moves, attacks, results, mechanics = [], [], [], []
    for parts, info, cfg in data:
        char, key = info["character"], info["session"]
        guide = cfg.get("guide")
        if not guide and (key, char) in {
                ("20261228-091717-pxn2sba1", "character_masochist"),
                ("20261228-092547-1y3kv131", "character_brawler")}:
            guide = record(char, 5)
        if not guide:
            continue
        result = "Win" if info["result"] == "victory" else f"Lost on {info['wave']}"
        label = LABEL[char]
        if char == "character_streamer" and guide.get("weapons") == ["slingshot"]:
            label += " (Lifat's Slingshot)"
        line = [f"[{label}]({guide['source']})", f"[{result}](./{key}/verified-game.json)"]
        inputs = sampled_controls(parts) if char == "character_soldier" else None
        motion = tactics(parts, sampled_inputs=inputs)
        opening, first, gear, core, avoid, style, movement = observed(parts, info, guide, motion=motion)
        print("| " + " | ".join(line + [opening, first, gear, core, avoid]) + " |")
        moves.append((label, result, style, movement))
        if char in MECHANICS or guide.get("attack_first"):
            metrics = list(measure(parts, info, motion=motion, sampled_inputs=inputs))
            if char in MECHANICS:
                mechanics.extend([[label, line[1], *r] for r in mechanic_results(char, metrics)])
        if guide.get("attack_first"):
            attacks.append([LABEL[char], line[1], *attack_observations(parts, info)])
            results.append([LABEL[char], line[1], *attack_results(metrics)])
    print("\n## Movement during combat\n")
    print("Counts are individual controller inputs. Most movement comes from the shared policy, "
          "pickup and escape logic. The table shows up to four of the most frequent special "
          "choices. Distances are medians of live samples with that target visible. Standing "
          "inputs do not account for momentum.\n")
    print("| Character | Result | Special movement inputs | Measured behavior |")
    print("|---|---|---|---|")
    for values in moves:
        print("| " + " | ".join(values) + " |")
    if mechanics:
        print("\n## Character mechanics by phase\n")
        print("Completed waves through 19. HP lost sums observed drops. Recovered HP excludes "
              "increases in the health cap. Recovery and wallet gains stop at the last observation "
              "before the timer ended. The final fraction of a second can be missing.\n")
        print("Bull counts hits with at least two enemies within 150 pixels of a recorded contact, "
              "using up to six visible enemies sampled within 100 ms before impact. "
              "Masochist shows the median peak increase in displayed damage over the first ten "
              "sampled seconds of a wave. Lich counts samples below full HP. Soldier compares "
              "movement inputs at exact observation ticks with a target in range and either "
              "all guns over 210 ms from firing or at least one ready gun in reach. Inputs cannot establish hits.\n")
        print("| Character | Result | Waves | Observation | HP lost | HP recovered | Materials |")
        print("|---|---|---:|---|---:|---:|---:|")
        for values in mechanics:
            print("| " + " | ".join(values) + " |")
    if attacks:
        print("\n## Damage-first runs and measured evasions\n")
        print("Stats come from the start of the last wave reached. The highest wave damage sums "
              "the game’s recorded weapon totals at a shop. It excludes wave 20 and other waves "
              "without a subsequent shop. A measured pass requires a change of movement, "
              "an estimated gap of 3 to 42 game pixels, and no observed contact or HP loss. "
              "The earlier movement projected across the same actor track would have overlapped it. "
              "These conservative counts are independent of the Dodge stat.\n")
        print("| Character | Result | Damage / attack speed / crit | HP / armor / Dodge | "
              "Highest recorded weapon damage | Bullet passes | Charge passes |")
        print("|---|---|---|---|---|---:|---:|")
        for values in attacks:
            print("| " + " | ".join(values) + " |")
        print("\n## Damage-first results\n")
        print("The opening streak counts consecutive completed waves from wave one with no "
              "observed HP loss. Healing can hide very short losses. Dodge rolls and shields "
              "can also prevent HP loss. Early income sums wallet changes before the timer "
              "expires, excluding bonus payouts. Elite totals cover waves with a completed "
              "shop record. A death before the shop is excluded from the denominator.\n")
        print("| Character | Result | Opening streak | HP loss events | Materials in waves 1–10 | Elites defeated |")
        print("|---|---|---:|---:|---:|---:|")
        for values in results:
            print("| " + " | ".join(values) + " |")


if __name__ == "__main__":
    report(checkpoints(verified_checkpoint()))
