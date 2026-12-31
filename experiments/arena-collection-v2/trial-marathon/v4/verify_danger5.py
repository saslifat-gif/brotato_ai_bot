"""Cross-check one controller attempt against native shop and wave records."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import re
from itertools import groupby

from v4.d5_report import render
from brotato_ai.ui.roster import PROFILES, family, main_stat
from v4.d5_loadout import (DEMON, ENTREPRENEUR, LABEL, PISTOL, RANGER, WELL_ROUNDED, check_opening,
                           check_display, choices_for, native_choice, opening_health,
                           starting_choice, starting_guns, valid_inventory, weapon_label)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def native_rows(log, character=WELL_ROUNDED, *, equipment=None, materials=None, difficulty=5):
    records = []
    for block in re.findall(r"--Run Data--(.*?)--Run Data end--", log, re.S):
        row = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "Wave" in row:
            records.append(row)
    # A full restart can append to the same log. Identify the opening record
    # before checking every wave through the end of this game.
    gold = "0" if character == ENTREPRENEUR else "30"
    if character in PROFILES:
        require(equipment is not None and valid_inventory(character, equipment), "Missing starting inventory")
        require(isinstance(materials, (int, float)) and 0 <= materials == int(materials), "Invalid starting cash")
        gold = str(int(materials))
    elif character != RANGER or equipment != ["weapon_smg_1"]*2:
        equipment = starting_guns(character)
    starts = [i for i, row in enumerate(records) if row["Wave"] == "1" and row.get("Gold") == gold
              and row.get("Character") == character
              and row.get("Level ups") == "0"
              and sorted(g.strip() for g in row.get("Weapons", "").split(",") if g.strip())
              == sorted(equipment)]
    require(starts, "No native fresh opening with the selected equipment")
    groups = [(key, list(group)) for key, group in
              groupby(records[starts[-1]:], key=lambda r: int(r["Wave"]))]
    for n, rows in groups:
        require(all(r["Danger"] == str(difficulty) and r["Character"] == character
                    for r in rows), f"Native character or difficulty changed in wave {n}")
    return groups


def check_controls(directory, commands, waves, terminal):
    """Check the command list and step counts against the recorded buttons and frames."""
    recorded = []
    sheet = directory/"shop.jsonl"
    require(sheet.exists() or not commands, "Missing UI recording")
    for line in sheet.read_bytes().splitlines() if sheet.exists() else ():
        row = json.loads(line)
        i = row["selected_index"]
        require(0 <= i < len(row["actions"]), "Invalid choice index")
        action = row["actions"][i]
        require(action["enabled"] and row["selected_role"] == action["role"], "Invalid UI choice")
        if action["role"] in ("open_pistol", "recycle_pistol"):
            require(action["choice"]["id"] == PISTOL
                    and row["build"]["character_id"] == RANGER
                    and PISTOL in [g["id"] for g in row["build"]["weapons"]], "Wrong pistol")
        recorded.append([row["wave"]["number"], row["phase"], action["role"], action["id"]])
    require(recorded == commands, "Shop buttons and command log differ")
    counts = Counter()
    last_wave = tick = published = 0
    with gzip.open(directory/"samples.jsonl.gz", "rb") as stream:
        for line in stream:
            frame = json.loads(line)
            n = frame["wave"]["number"]
            require(frame["tick"] > tick and frame["published_at_ms"] > published
                    and last_wave <= n <= last_wave+1, "Combat sample order")
            require(frame["applied"] in range(9) and frame["requested"] in range(9),
                    "Invalid movement sample")
            counts[n] += 1
            last_wave, tick, published = n, frame["tick"], frame["published_at_ms"]
    require(counts == {w["wave"]: (w["steps"] + 11)//12 for w in waves}, "Combat sample counts")
    require(terminal["tick"] > tick and terminal["published_at_ms"] > published, "Invalid terminal time")
    return {"ui_commands": len(recorded), "samples": sum(counts.values())}


def final_fight(directory, terminal):
    """Use monotonic game timestamps. The timer resets when both bosses die."""
    path = directory / "samples.jsonl.gz"
    if not path.is_file():
        return None
    first = None
    actors = {}
    with gzip.open(path, "rb") as frames:
        for line in frames:
            frame = json.loads(line)
            if frame["wave"]["number"] != 20:
                continue
            if first is None:
                first = frame
            for e in frame["enemies"]:
                if not (e.get("boss_roster") or e.get("is_boss")) or e.get("dead"):
                    continue
                actor = actors.setdefault(e["id"], dict(max_hp=e["max_health"], samples=0,
                                                       within_weapon_range=0))
                actor["samples"] += 1
                p, t = frame["player"]["position"], e["position"]
                distance = math.hypot(t["x"] - p["x"], t["y"] - p["y"])
                if distance <= frame["combat"]["weapon_range"] + e.get("radius", 0):
                    actor["within_weapon_range"] += 1
                actor["last_sample_hp"] = e["health"]
                actor["last_sample_time_left"] = round(frame["wave"]["time_left"], 3)
    require(first and first["wave"]["duration"] == 90, "Missing opening wave 20 sample")
    require(first["wave"]["time_left"] > 87, "Late wave 20 recording")
    elapsed = (terminal["published_at_ms"] - first["published_at_ms"]) / 1000
    require(elapsed > 0 and terminal["tick"] > first["tick"], "Invalid final wave clock")
    ended_early = (terminal["victory"] and len(actors) == 2 and elapsed < 89
                   and terminal["wave"].get("duration", 90) <= .2)
    return dict(seconds=round(elapsed, 3), duration=first["wave"]["duration"], bosses=actors,
                early_double_boss_clear=ended_early)


def axe_progress(builds, terminal, wave):
    """Measure actual persistent stats. Damage % includes contributions from items."""
    entering = builds.get(str(wave - 1), {})
    stats = entering.get("stats", {})
    end = terminal.get("build", {})
    ending_damage = None
    if end.get("character_id") == DEMON:
        ending_damage = end.get("stats", {}).get("stat_percent_damage")
    return dict(tiers=sorted(int(w[-1]) for w in entering.get("weapons", starting_guns(DEMON))),
                melee=stats.get("melee_damage", 0), attack_speed=stats.get("attack_speed", 0),
                entering_damage=stats.get("percent_damage", 0), ending_damage=ending_damage,
                dodge=stats.get("dodge", 0))


def roster_opening(character, settings, opening):
    """Verify actual native picks, including passives and weaponless starts."""
    setup = opening["selections"]
    picks = [s["selection"] for s in setup]
    require(settings["auto_start"] and not settings["restart"] and len(picks) >= 3
            and picks[:2] == ["start", character] and picks[-1] == f"difficulty_{settings.get('difficulty', 5)}"
            and opening["start_ui"] == picks, "Missing native roster setup")
    build = opening["difficulty_build"]
    equipment = [w["id"] for w in build["weapons"]]
    require(build["character_id"] == character and valid_inventory(character, equipment),
            "Unexpected equipment on difficulty screen")
    if character == "character_bull":
        # The native loading transition can leave the same difficulty button visible.
        # Verify every recorded press, including its path, with no weapon selection.
        require(not equipment and len(setup) in (3,4) and setup[2] == setup[-1],
                "Unexpected Bull loadout or difficulty selection")
        steps = [0, 1] + [3]*(len(picks)-2)
    else:
        require(all(family(w) for w in picks[2:-1]) and
                not (Counter(map(family, picks[2:-1])) - Counter(map(family, equipment))),
                "Weapon selection missing from opening inventory")
        steps = [0, 1] + [2]*(len(picks)-3) + [3]
    for step, control in zip(steps, setup):
        cell = dict(button=True, enabled=True, path=control["path"], item=control["selection"])
        require(native_choice([cell], step, cell["item"]) == control, "Invalid roster startup button")
    check_opening(opening["combat"], character, equipment)
    player = opening["player"]
    require(0 < player["health"] <= player["max_health"] and opening["wave"]["number"] == 1
            and opening["wave"]["time_left"] >= opening["wave"]["duration"] - 3, "Invalid roster opening")
    return equipment


def verify(directory: Path):
    def load(name):
        return json.loads((directory / (name+".json")).read_bytes())
    settings = load("settings")
    difficulty = settings.get("difficulty", 5)
    require(difficulty in range(7), "Unexpected difficulty")
    game = settings["settings"]
    character = settings.get("character", WELL_ROUNDED)
    require(character in LABEL, "Unknown character profile")
    require(game["enemy_scaling"] == dict(speed=1, health=1, damage=1), "Enemy scaling")
    require(not any(game[k] for k in ("retry_wave", "coop_mode_toggled", "endless_mode_toggled")),
            "Invalid mode")
    opening = load("opening")
    if settings.get("require_borderless"):
        require(game["fullscreen"] is False and check_display(opening.get("bridge", {})),
                "Missing borderless display confirmation")
    setup = opening.get("selections", [])
    equipment = starting_guns(character)
    if character in PROFILES:
        equipment = roster_opening(character, settings, opening)
    elif setup and character == RANGER and len(setup) == 5:
        equipment = roster_opening(character, settings, opening)
        require(opening["start_ui"] in (["start", RANGER, *starting_guns(RANGER), "difficulty_5"],
                                        ["start", RANGER, "weapon_smg_1", "weapon_smg_1", "difficulty_5"]),
                "Invalid second Ranger pick")
    elif setup:
        expected = list(choices_for(character))
        expected[-1] = f"difficulty_{difficulty}"
        offset = 3 if settings.get("from_difficulty") else 2 if settings.get("from_weapon") else 0
        require((settings.get("auto_start") or offset) and not settings["restart"] and len(setup) <= len(expected)-offset
                and opening["start_ui"] == [c["selection"] for c in setup] == expected[offset:offset+len(setup)]
                and all(native_choice([dict(button=True, enabled=True, path=c["path"],
                                              item=c["selection"])], i+offset, expected[i+offset]) == c
                        for i, c in enumerate(setup)), "Invalid startup selection")
    if character not in PROFILES:
        require(opening["wave"]["number"] == 1 and opening["wave"]["time_left"] >= 17
                and opening["player"]["health"] == opening_health(character)
                and opening["counters"]["materials"] == (0 if character == ENTREPRENEUR else 30),
                "Invalid opening")
    commands = load("commands")
    all_commands = commands
    if settings["restart"]:
        require(commands and commands[0][1:3] == ["game_over", "restart"]
                and commands[0][3].endswith("/RestartButton"), "Missing native full restart")
        commands = commands[1:]
    allowed = {"buy": ("BuyButton",), "lock": ("LockButton",), "reroll": ("RerollButton",),
               "take_item": ("TakeButton",), "recycle_item": ("DiscardButton",),
               "upgrade_choice": ("ChooseButton",), "next_wave": ("GoButton",)}
    phases = {"upgrade": {"reroll", "upgrade_choice"}, "shop": {"buy", "lock", "reroll", "next_wave"},
              "item_found": {"take_item", "recycle_item"}}
    current_wave = 1
    opened = sold = False
    for n, phase, role, path in commands:
        if role in ("open_pistol", "recycle_pistol"):
            require(character == RANGER and n == current_wave and phase == "shop"
                    and path.startswith("/root/Shop/") and not sold and ".." not in path
                    and not any(s in path.lower() for s in ("banbutton", "shopitem", "retry")),
                    "Invalid pistol action")
            button = path.rsplit("/", 1)[-1]
            if role == "open_pistol":
                require(not opened and button.lstrip("@").startswith("InventoryElement"), "Pistol selection")
                opened = True
            else:
                require(opened and button in ("RecycleButton", "DiscardButton", "SellButton"), "Pistol recycle")
                sold = True
            continue
        require(n == current_wave and role in phases.get(phase, ()), f"Unexpected UI phase in wave {n}")
        require(path.startswith("/") and "retry" not in path.lower() and ".." not in path
                and path.split("/")[-1] in allowed.get(role, ()), f"Invalid action in wave {n}: {path}")
        if role == "next_wave":
            current_wave += 1
    terminal = load("terminal")
    require(opening.get("session") == terminal.get("session"), "Game session changed")
    finish = load("finish")
    waves = [json.loads(l) for l in (directory/"waves.jsonl").read_bytes().splitlines()]
    last = finish["wave"]
    require(1 <= last <= 20 and last == current_wave, "Unexpected final wave")
    expected = list(range(1, last+1))
    require([w["wave"] for w in waves] == expected == [w["wave"] for w in finish["waves"]],
            "Missing or repeated combat wave")
    require([n for n, _, role, _ in commands if role == "next_wave"] == expected[:-1],
            "Expected one native Go button per shop")
    require(all(w["outcome"] == "cleared" and w["steps"] > 0 and w["hp"] > 0
                for w in waves[:-1]), "Incomplete wave")
    require(waves == finish["waves"] and waves[-1]["outcome"] == finish["outcome"],
            "Controller log mismatch")
    require(sum(finish["policy_steps"].values()) == sum(w["steps"] for w in waves), "Combat step count")
    audit = check_controls(directory, all_commands, waves, terminal)
    builds = load("builds") if last > 1 else {}
    require(list(map(int, builds)) == expected[:-1], "Missing shop snapshot")
    log = (directory/"native.log").read_text(encoding="utf-8-sig", errors="replace")
    native = native_rows(log, character, difficulty=difficulty, equipment=equipment, materials=opening["counters"]["materials"])
    require([n for n, _ in native] == expected, "Native wave sequence differs")
    for n, records in native:
        require(len(records) == 2 or (n == last and len(records) == 1),
                f"Unexpected native wave record count at wave {n}")
        require(int(records[0]["Gold"]) == waves[n-1]["start_cash"], f"Opening cash in wave {n}")
        if n == 1:
            continue
        b = builds[str(n-1)]
        require(b["difficulty"] == difficulty and b["wave"] == n-1 and b["retries"] == 0 and b["zone"] == 0
                and not b["endless"] and not b["coop"] and b["scaling"] == game["enemy_scaling"]
                and b["character"] == character, f"Shop configuration at {n-1}")
        guns = [x.strip() for x in records[0].get("Weapons", "").split(",") if x.strip()]
        items = [x.strip() for x in records[0]["Items"].split(",") if x.strip()]
        require(Counter(items) == Counter(b["items"]), f"Item mismatch in wave {n}")
        require(valid_inventory(character, guns) and Counter(guns) == Counter(b["weapons"]),
                f"Weapon mismatch in wave {n}")
        if character == RANGER:
            recycled = any(i < n and role == "recycle_pistol" for i, _, role, _ in commands)
            require((PISTOL in guns) == (PISTOL in equipment and not recycled), f"Starter pistol mismatch in wave {n}")
    # An earlier game can share the log. Only accept the marker associated
    # with this final wave, alongside the bridge's actual terminal state.
    end = log.rsplit("--Run Data end--", 1)[-1].splitlines()
    win = (last == 20 and finish["outcome"] == "victory" and finish["native_victory"] is True
           and terminal["victory"] is True and terminal["dead"] is False and terminal["phase"] == "victory"
           and terminal["wave"]["number"] == 20 and waves[-1]["hp"] > 0
           and waves[-1]["steps"] > 0 and finish.get("native_dead") is False
           and len(native[-1][1]) == 2 and "is_run_won" in end and "is_run_lost" not in end)
    require(win or (finish["outcome"] == "death" and terminal["dead"] and not terminal["victory"]),
            "Missing explicit terminal signal")
    return dict(victory=win, danger=difficulty, character=LABEL[character], weapon=weapon_label(character, equipment),
                ghost_axes=axe_progress(builds, terminal, last) if character == DEMON else None,
                wave=last, native_waves=len(native),
                verified_shops=len(builds), retries=0, elapsed_seconds=finish["elapsed"],
                policy_steps=finish["policy_steps"], total_kills=sum(w["kills"] for w in waves),
                phase=terminal["phase"], final_wave=waves[-1], native_win_marker="is_run_won" in end,
                control_audit=audit, startup_selections=[c["selection"] for c in setup],
                final_fight=final_fight(directory, terminal) if last == 20 else None,
                retry_wave=game["retry_wave"], enemy_scaling=game["enemy_scaling"],
                no_hit_waves=[w["wave"] for w in waves if w.get("hits") == 0],
                bridge=opening.get("bridge", {}).get("mod_version"),
                **({"display": opening["bridge"]["display"]} if settings.get("require_borderless") else {}),
                bridge_retry_disabled="evaluation_no_retry_v1" in opening.get("bridge", {}).get("capabilities", []))


def export(directory, summary):
    character = json.loads((directory/"settings.json").read_bytes()).get("character", WELL_ROUNDED)
    (directory/"report.html").write_text(render(directory, summary), encoding="utf8")
    (directory/"verified.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
    builds = json.loads((directory/"builds.json").read_bytes()) if summary["verified_shops"] else {}
    with (directory/"progress.csv").open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f)
        opening = json.loads((directory/"opening.json").read_bytes()).get("difficulty_build", {})
        equipment = ([w["id"] for w in opening.get("weapons", [])] if opening else starting_guns(character))
        stat = main_stat(character, equipment) if character in PROFILES else (
            "melee_damage" if character == DEMON else "ranged_damage")
        keys = [stat, "percent_damage", "attack_speed", "speed", "armor",
                "lifesteal", "dodge", "piercing", "harvesting"]
        out.writerow(["wave", "encounter", "start_hp", "min_hp", "end_hp", "hits", "net_hp_lost_on_hits",
                      "kills", "start_materials", "end_materials",
                      "weapon_tiers" if character in PROFILES else
                      {DEMON: "ghost_axe_tiers", ENTREPRENEUR: "shotgun_tiers"}.get(character, "smg_tiers"),
                      *keys, "outcome"])
        for row in json.loads((directory/"finish.json").read_bytes())["waves"]:
            b = builds.get(str(row["wave"] - 1), {"weapons": equipment,
                         "stats": {"speed": 5, "harvesting": 8} if character == WELL_ROUNDED else {}})
            out.writerow([row["wave"], ", ".join(row["names"]) or ("horde" if row["horde"] else "normal"),
                          row["start_hp"], row["low_hp"], row["hp"], row["hits"], row["damage"],
                          row["kills"], row["start_cash"], row["cash"],
                          " ".join(sorted(x[-1] for x in b["weapons"] if character != RANGER or x != PISTOL)),
                          *(b["stats"].get(k, 0) for k in keys), row["outcome"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    # The first live PowerShell wrapper copies godot.log after the controller
    # exits. Recover only this match's game-owned native record before auditing.
    root = Path(__file__).resolve().parents[1]
    if args.directory.resolve() == root / "match-001":
        native = args.directory / "native.log"
        if b"--Run Data--" not in native.read_bytes():
            profile = root.parent / "live-team/marathon/fresh/profile/Brotato"
            source, = profile.glob("765*/log.txt")
            settings = json.loads(source.with_name("settings.json").read_bytes())
            require(settings["current_profile_id"] == 0, "Wrong active profile")
            require(source.stat().st_mtime >= (args.directory / "settings.json").stat().st_mtime,
                    "Stale native log")
            raw = source.read_bytes()
            require(b"--Run Data--" in raw, "Missing native run data")
            temp = native.with_suffix(".tmp")
            temp.write_bytes(raw)
            temp.replace(native)
    summary = verify(args.directory)
    export(args.directory, summary)
    print(json.dumps(summary, indent=2))
