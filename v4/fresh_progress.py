"""Read a saved, isolated run. An installed Steam save is never used for credit."""
import json
from pathlib import Path

from v4.d5_loadout import LABEL
from v4.d5_menu import effect_id
from v4.live_storage import open_log


def read_save(folder):
    (save,) = (Path(folder) / "match-001/profile/Brotato").glob("*/save_v3_2.json")
    raw = json.loads(save.read_bytes())
    if raw["data"].get("is_unlock_all_save") != 0:
        raise ValueError("Expected a fresh progression profile")
    return raw


def progress(folder):
    raw = read_save(folder)
    available = {c for c in LABEL if int(effect_id(c)) in raw["characters_unlocked"]}
    levels, wins = {}, {}
    for entry in raw["difficulties_unlocked"]:
        c = entry["character_id"]
        if c not in available:
            continue
        zone = next(z for z in entry["zones_difficulty_info"] if z["zone_id"] == 0)
        levels[c] = min(6, zone["max_selectable_difficulty"])
        best = zone["max_difficulty_beaten"]
        if (best["wave_number"] == 20 and not best["is_coop"] and not best["retries"]
                and all(best["enemy_" + k] == 1 for k in ("health", "speed", "damage"))):
            wins[c] = best["difficulty_value"]
    return levels, wins


def five_star(folder):
    return {c for c, level in progress(folder)[1].items() if level >= 5}


def history(folder):
    """Trace real checkpoint parents, including sessions that continued a stopped game."""
    folder = Path(folder)
    seen = set()
    while True:
        if folder.name in seen:
            raise ValueError("Loop in checkpoint history")
        seen.add(folder.name)
        config = json.loads((folder / "config.json").read_bytes())
        integrity = json.loads((folder / "integrity.json").read_bytes())
        if (not integrity["reload"] or config["initial"] != integrity["initial"]
                or integrity["trained_steps"] != integrity["updates"] * config["rollout"]
                or not (0 <= integrity["steps"] - integrity["trained_steps"] < config["rollout"])):
            raise ValueError(f"Unverified checkpoint at {folder.name}")
        yield folder, config, integrity
        parent = config.get("continued_from")
        if not parent:
            if not config.get("new_profile") or config.get("games") != 1:
                raise ValueError("Missing fresh profile origin")
            return
        if Path(parent).name != parent or parent.startswith("."):
            raise ValueError("Invalid checkpoint reference")
        folder = folder.parent / parent
        if json.loads((folder / "integrity.json").read_bytes())["final"] != integrity["initial"]:
            raise ValueError("Checkpoint chain mismatch")


def resumable_shop(folder):
    """Accept only the latest native shop, after every logged combat wave."""
    folder = Path(folder)
    if (folder.parent / "verified").read_text().strip() != folder.name:
        raise ValueError("Resume requires the latest verified save")
    chain = list(history(folder))
    _, cfg, check = chain[0]
    return check_interruption(folder, cfg, check)[:3]


def stopped_at_wave_entry(match, status, snapshot):
    """A stop during a shop can be acknowledged on the next combat observation.

    The controller writes the action to the previous wave. The caller must
    also verify the full decision history and that no new-wave action exists.
    """
    if (status.get("outcome") != "stop" or status.get("wave") != snapshot["wave"] + 1
            or not 0 <= status["wave_length"] - status["wave_left"] <= .5
            or status.get("kills") != 0 or status.get("physics_hz") != 60
            or status.get("time_scale") != 1 or status.get("materials") != snapshot["gold"]):
        return False
    trades = match / "shop.jsonl"
    if not trades.is_file():
        return False
    last = None
    with trades.open("rb") as stream:
        for line in stream:
            if line.strip():
                last = line
    if not last:
        return False
    row = json.loads(last)
    build = row["build"]
    return (row["selected_role"] == "next_wave" and row["wave"]["number"] == snapshot["wave"]
            and row["counters"]["materials"] == snapshot["gold"]
            and build["character_id"] == snapshot["character"]
            and build["stats"]["stat_max_hp"] == status["hp"] == status["max_hp"]
            and all([i["id"] for i in build[k]] == snapshot[k] for k in ("weapons", "items")))


def check_interruption(folder, cfg, check):
    """Verify the exact wave and any in-flight action at an interrupted shop."""
    from v4.d5_menu import snapshot, validate
    state = json.loads((folder / "session.json").read_bytes())
    if state["state"] not in ("stop", "error") or any(
            state[k] != check[k] for k in ("steps", "updates")):
        raise ValueError("Expected an interrupted training session")
    match = folder / "match-001"
    (path,) = (match / "profile/Brotato").glob("*/run_v3_2.json")
    data = json.loads(path.read_bytes())["current_run_state"]
    character = cfg.get("character") or "character_well_rounded"
    level = cfg.get("danger") or 0
    wave = data["current_wave"]
    if not data["has_run_state"] or wave not in range(1, 20):
        raise ValueError("No resumable native shop")
    saved = snapshot(path, wave)
    validate(saved, character, difficulty=level)
    status = json.loads((match / "status.json").read_bytes())
    transition = status["wave"] != wave
    if (status.get("time_scale", 1) != 1 or (transition and not (
            state["state"] == "stop" and cfg.get("background_updates")
            and stopped_at_wave_entry(match, status, saved)))):
        raise ValueError("Native shop and last played wave do not agree")
    levels, _ = progress(folder)
    if character not in levels or levels[character] < level:
        raise ValueError("Shop character or difficulty is locked")
    if cfg.get("background_updates"):
        with open_log(match / "decisions.jsonl") as stream:
            decisions = [json.loads(x)["wave_number"] for x in stream if x.strip()]
        # The last action before entering a shop is logged by the movement
        # controller. If the shop raises, step() never returns that transition
        # to PPO. Account for it separately without crediting a training step.
        pending = len(decisions) - check["steps"] - check["inference_only"]
        if (pending not in ((0, 1) if state["state"] == "error" else (0,))
                or not decisions or decisions[-1] != wave
                or decisions != sorted(decisions)
                or (transition and len(decisions) != status["match_steps"])
                or not 0 <= len(decisions) - status["match_steps"] <= 24):
            raise ValueError("Invalid decision record at shop interruption")
    else:
        pending = 0
    return character, level, cfg.get("objective"), wave, pending


def match_records(chain, opening):
    """Combine only consecutive sections of a single native run."""
    cfg = chain[0][1]
    records, interrupts = [], []
    section = 0
    while cfg.get("new_match") is False and cfg.get("continued_from"):
        section += 1
        previous, previous_cfg, integrity = chain[section]
        pm = previous / "match-001"
        char, level, goal, wave, pending = check_interruption(previous, previous_cfg, integrity)
        if ((char, level, goal) != (cfg["character"], cfg["danger"], cfg.get("objective"))
                or json.loads((pm / "opening.json").read_bytes()) != opening):
            raise ValueError("Resume does not match the interrupted game")
        part = [json.loads(x) for x in (pm / "waves.jsonl").read_bytes().splitlines()]
        if part and part[-1].get("outcome") == "stop":
            part.pop()
        if not part or part[-1]["wave"] != wave or any(r["outcome"] != "training" for r in part):
            raise ValueError("Missing played wave before continuation")
        records[:0] = part
        interrupts.insert(0, dict(session=previous.name, shop=wave, pending_action=pending))
        cfg = previous_cfg
    return section, records, interrupts


def verify_game(folder):
    """Require a finished game, a matching native save and a continuous PPO history."""
    folder = Path(folder)
    match = folder / "match-001"
    state = json.loads((folder / "session.json").read_bytes())
    status = json.loads((match / "status.json").read_bytes())
    if state["state"] not in ("victory", "death") or state["state"] != status["outcome"]:
        raise ValueError("Expected a completed match")
    (run,) = (match / "profile/Brotato").glob("*/run_v3_2.json")
    if json.loads(run.read_bytes())["current_run_state"]["has_run_state"]:
        raise ValueError("The game still has a resumable run")
    settings = json.loads(run.with_name("settings.json").read_bytes())["settings"]
    if (settings["retry_wave"] or settings["enemy_scaling"] != dict(damage=1, speed=1, health=1)
            or settings["endless_mode_toggled"] or settings["coop_mode_toggled"]):
        raise ValueError("Unexpected difficulty settings")
    chain = list(history(folder))
    _, cfg, check = chain[0]
    if not (folder / "policy_final.zip").is_file() or any(
            status[k] != state[k] or check[k] != state[k] for k in ("steps", "updates")):
        raise ValueError("Training totals do not match")
    if cfg.get("inference_only"):
        from v4.practice.runtime import digest
        arena = check["arena_trial"]
        if (cfg.get("background_updates") or check["steps"] or check["updates"] or
                not status.get("frozen") or arena["initial"] != arena["final"] or
                arena["initial"] != cfg["arena_trial"]["initial"] or not arena["reload"] or
                arena["updates"] or arena["sha256"] != cfg["arena_trial"]["sha256"] or
                digest(folder/"arena_final.zip") != arena["sha256"]):
            raise ValueError("Expected frozen arena gameplay")
        movement = cfg["arena_trial"].get("movement")
        if movement and movement.get("name") == "boss_lab_large":
            archive = folder / "boss-lab"
            if (status.get("movement_model") != movement["name"] or
                    status.get("large_predictions") != check["inference_only"] or
                    arena.get("movement") != dict(movement, decisions=check["inference_only"], updates=0)
                    or digest(archive/"large.pt") != movement["sha256"]
                    or digest(archive/"actor.npy") != movement["head"]
                    or digest(archive/"batch.so") != movement["library"]):
                raise ValueError("The frozen Boss Lab policy or its decision count changed")
    if cfg.get("background_updates") or cfg.get("inference_only"):
        with open_log(match / "decisions.jsonl") as stream:
            decisions = sum(1 for line in stream if line.strip())
        if (decisions != status["match_steps"]
                or check["inference_only"] != status["inference_only"]
                or decisions != check["steps"] + check["inference_only"]):
            raise ValueError("Live decisions do not match training and inference counts")
    opening = json.loads((match / "opening.json").read_bytes())
    choices = [r["selection"] for r in opening["choices"]]
    name = cfg.get("character", "character_well_rounded")
    level = cfg.get("danger") or 0
    if choices[:2] != ["start", name] or choices[-1] != f"difficulty_{level}":
        raise ValueError("Opening selections do not match the game")
    section, waves, interruptions = match_records(chain, opening)
    waves += [json.loads(x) for x in (match / "waves.jsonl").read_bytes().splitlines()]
    if [r["wave"] for r in waves[:-1]] != list(range(1, status["wave"] + 1)):
        raise ValueError("Missing wave record")
    if any(r.get("time_scale", 1) != 1 for r in waves):
        raise ValueError("Expected normal speed")
    save = read_save(folder)
    data = save["data"]
    levels, wins = progress(folder)
    won = state["state"] == "victory"
    if won and (status["wave"] != 20 or wins.get(name, -1) < level):
        raise ValueError("Clear not confirmed by game save")
    parent = chain[section + 1][0]
    old = read_save(parent)
    elapsed = status["elapsed"]
    updates = check["updates"]
    for path, _, meta in chain[1:section+1]:
        during = read_save(path)["data"]
        if during["run_started"] != data["run_started"] or during["run_won"] != old["data"]["run_won"]:
            raise ValueError("Another game began during the continuation")
        elapsed += json.loads((path / "match-001/status.json").read_bytes())["elapsed"]
        updates += meta["updates"]
    before, prior_wins = progress(parent)
    if (not before.keys() <= levels.keys() or name not in before or before[name] < level
            or any(wins.get(c, -1) < n for c, n in prior_wins.items())
            or data["run_started"] != old["data"]["run_started"] + 1
            or data["run_won"] != old["data"]["run_won"] + int(won)):
        raise ValueError("Unexpected change in profile progression")
    return dict(session=folder.name, origin=chain[-1][0].name, game=data["run_started"],
                character=name, danger=level, result=state["state"], wave=status["wave"],
                elapsed=round(elapsed, 2), updates=updates, interruptions=interruptions,
                total_updates=sum(meta["updates"] for _, _, meta in chain),
                new_characters=sorted(levels.keys() - before.keys()), unlocked=len(levels),
                highest=max(levels.values()), five_star=sorted(five_star(folder)),
                total=len(LABEL), victories=data["run_won"])
