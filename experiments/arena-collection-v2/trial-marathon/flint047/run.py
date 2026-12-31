"""One fresh Loud Ghost Flint match."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
import traceback
import zipfile
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

from brotato_ai.training.checkpoints import load_temporal_checkpoint
from v4.config import load_config
from v4.rounded_loadout import LABEL, PROFILES, WELL_ROUNDED, check_opening
from v4.rounded_menu import D5Menu as BaseMenu, snapshot, validate
from v4.rounded_loadout import native_choice
class D5Menu(BaseMenu):
    def choose_trade(self,state):
        if state['phase'] in ('upgrade','item_found'):
            self.sync_live_stats(state)
            return self.dots_shop.choose(self,state,None)
        return super().choose_trade(state)

    def next_setup_choice(self,state):
        if state.get("scene")=="CharacterSelection":
            return native_choice(state["ui"]["opening"],1,"character_loud")
        if state.get("scene")=="DifficultySelection":
            b=state.get("build",{})
            if b.get("character_id")!="character_loud" or [g["id"] for g in b.get("weapons",[])]!=["weapon_ghost_flint_1"]:return None
            return native_choice(state["ui"]["opening"],3,"difficulty_5")
        if state.get("scene")=="WeaponSelection":
            if state.get("build",{}).get("character_id")!="character_loud":return None
            return native_choice(state["ui"]["opening"],2,"weapon_ghost_flint_1")
        return super().next_setup_choice(state)
from v4.practice.economy import EconomyVectorizer
from v4.env.brotato_api_env import BrotatoApiEnv
from v4.reward import ApiRewardEngine

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {"frozen": "horde_baseline.zip", "horde": "horde_final.zip", "boss": "boss_final.zip"}


def targets(state):
    return [enemy.get("id", "unknown") for enemy in state.get("enemies", ())
            if not enemy.get("dead") and any(enemy.get(k) for k in ("is_boss", "is_elite", "boss_roster"))]


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=True, indent=2, default=str), encoding="utf8")
    # On Windows a concurrent reader can briefly block the atomic rename.
    # A stale progress display must never interrupt live combat. Evidence
    # files are mandatory and get a bounded retry before reporting an error.
    for attempt in range(12):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if path.name == "status.json":
                return
            if attempt == 11:
                raise
            time.sleep(.025 * (attempt + 1))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_sources(output, profile, files):
    """Retain the actual Python sources and the bridge staged for this game."""
    src = output/"source"
    src.mkdir()
    staged = profile.resolve().parents[1]/"steamapps"/"common"/"Brotato"/"mods"
    packages = list(staged.glob("Lifat-BrotatoRLBridge-*.zip"))
    hashes = {}
    for name in files:
        path = ROOT/name
        content = path.read_bytes()
        if name.startswith("v4/mod/") and len(packages) == 1:
            with zipfile.ZipFile(packages[0]) as package:
                content = package.read("mods-unpacked/Lifat-BrotatoRLBridge/" + path.name)
        (src/path.name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    return hashes


def num(state):
    return int(state["wave"]["number"])


def compact(state, action, info):
    base = {k: state.get(k) for k in ("tick", "published_at_ms", "wave", "player", "arena",
                                      "enemies", "projectiles", "attack_indicators", "pickups",
                                      "combat", "counters", "projectile_paths")}
    base.update(requested=action, applied=int(info["applied_action"]), source=info["hazard_source"])
    return base


def play(env, menu, policies, output):
    print("Waiting for a fresh wave 1", flush=True)
    obs, meta = env.reset()
    initial = env.last_state
    if menu.pick_character:
        if not menu.starts:
            raise ValueError("Wait for the bot to select a weapon for the chosen character")
        path = output/"settings.json"
        settings = json.loads(path.read_bytes())
        settings["character"] = menu.character
        save(path, settings)
    selection = menu.setup_views.get("DifficultySelection", {}).get("build", {})
    equipped = [w["id"] for w in selection.get("weapons", [])]
    if equipped != ["weapon_ghost_flint_1"]:
        raise ValueError("Expected Ghost Flint at difficulty selection")
    check_opening(initial.get("combat", {}), menu.character, equipped)
    if (num(initial) != 1 or initial["phase"] != "combat"
            or initial["wave"]["time_left"] < initial["wave"]["duration"] - 3
            or bool(menu.restart) != bool(menu.started)):
        raise RuntimeError("Only a new run from the difficulty screen or full restart can count")
    save(output / "opening.json", dict(wave=initial["wave"], player=initial["player"],
         combat=initial["combat"], counters=initial["counters"], session=initial.get("session"),
         bridge=env.server.last_hello, start_ui=meta["ui_sent"], selections=menu.starts,
         difficulty_build=selection))
    start = time.time()
    results = []
    branches = Counter()
    last = 0
    cur = None
    recent = deque(maxlen=12)
    first_frame_ms = None
    with (output/"waves.jsonl").open("w", encoding="utf8", buffering=1) as waves, \
            gzip.open(output/"hits.jsonl.gz", "wt", compresslevel=1) as hits, \
            gzip.open(output/"wave-end.jsonl.gz", "wt", compresslevel=1) as wave_end, \
            gzip.open(output/"samples.jsonl.gz", "wt", compresslevel=1) as samples:
        while True:
            s = env.last_state
            n, hp = num(s), s["player"]["health"]
            timer = s["wave"]["time_left"]
            cash = s["counters"]["materials"]
            names = targets(s)
            kind = "boss" if names else "horde" if s["wave"].get("is_horde") else "frozen"
            if "joint_strike" in policies:
                kind = "joint_strike"
            if not cur:
                previous = 0
                if n != len(results)+1:
                    raise RuntimeError("Nonconsecutive waves")
                recent.clear()
                first_frame_ms = s["published_at_ms"]
                cur = dict(wave=n, steps=0, start_hp=hp, start_cash=cash, low_hp=hp, damage=0,
                           hits=0, idle=0, overrides=0, names=[], horde=s["wave"].get("is_horde"),
                           duration=s["wave"]["duration"])
                print("Wave", n, "HP", hp, "materials", cash, flush=True)
            menu.hp = s["player"]["max_health"]
            cur.update(steps=cur["steps"]+1, kills=s["counters"]["kills"], cash=cash,
                       hp=hp, max_hp=menu.hp, low_hp=min(cur["low_hp"], hp),
                       time_left=round(timer, 2), names=sorted(set(cur["names"]+names)))
            branches[kind] += 1
            if time.time()-last > 2:
                save(output/"status.json", dict(elapsed=round(time.time()-start), current=cur,
                    steps=branches, last_build=menu.builds.get(n-1)))
                last = time.time()
            if kind == "joint_strike":
                action = policies[kind].predict(s, previous)[0]
            else:
                action = int(policies[kind].predict(obs, deterministic=False)[0].item())
            obs, _, done, truncated, info = env.step(action)
            previous = int(info["applied_action"])
            after = env.last_state
            cur["overrides"] += int(info["safety_overridden"])
            cur["idle"] += int(info["applied_action"] == 0)
            frame = compact(s, action, info)
            recent.append(frame)
            # Keep the original audit sample cadence. Capture the closing
            # seconds separately so pickup routes can be checked at each step.
            if timer <= 5.5:
                print(json.dumps(frame, separators=(",", ":")), file=wave_end)
            if cur["steps"] % 12 == 1:
                print(json.dumps(frame, separators=(",", ":")), file=samples)
            dead, victory = bool(after.get("dead")), bool(after.get("victory"))
            if num(after) == n and not victory:
                lost = hp if dead else hp-after["player"]["health"]
                if lost > 0 and (dead or after["phase"] == "combat"):
                    cur["damage"] += lost
                    cur["hits"] += 1
                    print("Hit", n, round(timer, 2), hp, "->", hp-lost, info["hazard_source"], flush=True)
                    print(json.dumps(dict(lost=lost, frames=list(recent)), separators=(",", ":")), file=hits)
                    hits.flush()
            if not (done or truncated or num(after) != n):
                continue
            if not done and not truncated and num(after) == n+1 and n < 20:
                build = snapshot(menu.run_path, n) or menu.builds.get(n)
                if build is None:
                    raise RuntimeError("Cannot verify the last completed shop")
                validate(build, menu.character, difficulty=menu.difficulty)
                menu.builds[n] = build
                save(output/"builds.json", menu.builds)
                outcome = "cleared"
            elif victory and not dead and n == 20 and len(results) == 19:
                outcome = "victory"
            elif dead:
                outcome = "death"
                cur.update(hp=0, low_hp=0)
            else:
                outcome = "interrupted"
            # On a double boss kill, the game resets the wave timer to
            # 0.1 seconds. Preserve the combat clock separately.
            cur.update(outcome=outcome, elapsed=round(time.time()-start, 1),
                       combat_seconds=round((s["published_at_ms"] - first_frame_ms) / 1000, 3))
            print(json.dumps(cur), file=waves)
            print("Result", cur, flush=True)
            results.append(cur)
            if outcome == "cleared":
                last = 0
                cur = None
                continue
            save(output/"terminal.json", after)
            save(output/"commands.json", menu.commands)
            save(output/"status.json", dict(elapsed=cur["elapsed"], current=cur,
                 steps=branches, last_build=menu.builds.get(n-1), outcome=outcome))
            native = menu.run_path.with_name("log.txt")
            if native.is_file():
                # The bridge can publish a terminal state a few frames before
                # the game flushes the corresponding text entry.
                marker = b"is_run_won" if victory else b"is_run_lost"
                deadline = time.monotonic() + 5
                while True:
                    raw = native.read_bytes()
                    if marker in raw.rsplit(b"--Run Data end--", 1)[-1] or time.monotonic() >= deadline:
                        break
                    time.sleep(.1)
                (output/"native.log").write_bytes(raw)
            if "joint_strike" in policies:
                save(output/"joint_strike.json", dict(movement=policies["joint_strike"].steps, shop=menu.dots_shop.steps,
                     fallback=False,**policies["joint_strike"].summary(),collector=policies["joint_strike"].telemetry.tolist(),
                     overrides=sum(r["overrides"] for r in results), shots=policies["joint_strike"].tracker.counts()))
            save(output/"finish.json", dict(outcome=outcome, wave=n, native_victory=victory,
                 native_dead=dead, phase=after["phase"], verified_shops=len(menu.builds),
                 elapsed=cur["elapsed"], policy_steps=branches, waves=results))
            return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path, help="Brotato user data directory")
    parser.add_argument("--models", type=Path, default=ROOT/"models/online-learning-20261216-222804-horde-boss-upaiozuf")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--character", choices=tuple(LABEL), default=WELL_ROUNDED)
    start_mode = parser.add_mutually_exclusive_group()
    start_mode.add_argument("--restart", action="store_true", help="Press native full Restart once from a defeat")
    start_mode.add_argument("--auto-start", action="store_true", help="Select the fresh game loadout")
    start_mode.add_argument("--from-difficulty", action="store_true", help="Check a manual loadout and select Danger 5")
    start_mode.add_argument("--from-weapon", action="store_true", help="Check the character and select weapon and Danger 5")
    start_mode.add_argument("--pick-character", action="store_true", help="Wait for a player to pick a supported character")
    parser.add_argument("--no-trajectory", action="store_true", help="Use the original combat arbitration")
    parser.add_argument("--require-borderless", action="store_true", help="Check the display before choosing Start")
    parser.add_argument("--check", action="store_true", help="Validate checkpoint loading without connecting")
    parser.add_argument("--seed", type=int, default=23, help="Policy sampling only. Does not set game RNG.")
    parser.add_argument("--difficulty", type=int, choices=range(7), required=True)
    args = parser.parse_args()
    if args.seed!=277 or args.difficulty!=5 or (not args.check and args.output.resolve()!=ROOT/'match-047'):
        parser.error('One D5 run only')
    if not args.check and not (ROOT/"flint047/attempt-047.json").exists():parser.error("Use once.py")
    if not args.auto_start or args.character != "character_loud":
        parser.error("Use a verified single-weapon Ghost Flint starter and auto-start")
    args.dots_nightmare = True
    difficulty = args.difficulty
    if args.character in PROFILES and not (args.auto_start or args.check):
        parser.error("Use --auto-start for a roster character so its native equipment can be checked.")
    torch.set_num_threads(1)
    # The shared runtime sets interop threads exactly once on import.
    torch.manual_seed(args.seed)
    output = args.output.resolve()
    output.mkdir(exist_ok=False, parents=True)
    settings_path, = args.profile.glob("765*/settings.json")
    career=ROOT.parent/"live-team/marathon"
    if args.profile.resolve() != career/"fresh/profile/Brotato" or json.loads(settings_path.read_bytes())["current_profile_id"] != 0:
        raise RuntimeError("Select the isolated marathon slot 1")
    save_data=json.loads(settings_path.with_name("save_v3_0.json").read_bytes())
    from functools import reduce
    native_id=reduce(lambda h,x:(33*h+ord(x))%2**32,args.character,5381)
    if reduce(lambda h,x:(33*h+ord(x))%2**32,"weapon_ghost_flint",5381) not in save_data["weapons_unlocked"]:raise ValueError("Ghost Flint locked")
    if native_id not in save_data["characters_unlocked"]:
        raise RuntimeError("Character is locked on this profile")
    data=save_data["data"]
    ledger=json.loads((career/"progress.json").read_bytes())
    records=ledger["records"]
    if data["is_unlock_all_save"] != 0 or data["run_started"] != len(records)+len(ledger.get("interruptions",[])) or data["run_won"] != sum(r["victory"] for r in records):
        raise RuntimeError("Reconcile the native career with the verified ledger first")
    ongoing=json.loads(settings_path.with_name("run_v3_0.json").read_bytes())["current_run_state"]
    if ongoing["has_run_state"]:
        raise RuntimeError("An active run already exists")
    limits=[z["max_selectable_difficulty"] for c in save_data["difficulties_unlocked"]
            if c["character_id"]==args.character for z in c["zones_difficulty_info"] if z["zone_id"]==0]
    if difficulty > max(limits,default=0):
        raise RuntimeError("This difficulty is locked")
    settings = json.loads(settings_path.read_bytes())["settings"]
    if (settings["retry_wave"] or settings["endless_mode_toggled"] or settings["coop_mode_toggled"]
            or settings["enemy_scaling"] != {"health": 1, "damage": 1, "speed": 1}):
        raise RuntimeError("Use standard scaling, solo mode, Endless off, Retry wave off")
    cfg = load_config(dict(BROTATO_V4_RESET_TIMEOUT="240", BROTATO_V4_STATE_TIMEOUT="30",
         BROTATO_V4_AUTOMATE_MENUS="1", BROTATO_V4_SAFETY_SHIELD="1", BROTATO_V4_LATE_WAVE_FOCUS="1",
         BROTATO_V4_UI_DATASET="off", BROTATO_V4_COMBAT_DATASET="off", BROTATO_V4_POLICY_MODE="HANDCRAFTED"))
    vectorizer = EconomyVectorizer()
    models = {}
    if args.dots_nightmare:
        from adapter import Movement,pins
        from adapter import Shop
        assert torch.get_num_interop_threads()==1
        fingerprints=pins()
        if fingerprints!=json.loads((ROOT/"flint047/pins.json").read_bytes()):raise ValueError("Unexpected model change")
        models["joint_strike"]=Movement(output)
        shop=Shop(models["joint_strike"])
        torch.manual_seed(args.seed)
    else:
        fingerprints = {k:digest(args.models/v) for k,v in WEIGHTS.items()}
    for k, name in (() if args.dots_nightmare else WEIGHTS.items()):
        model = load_temporal_checkpoint(str(args.models/name), device="cpu")
        model.policy.set_training_mode(False)
        model.predict(np.zeros(vectorizer.observation_size, np.float32), deterministic=False)
        models[k] = model
    save(output/"settings.json", dict(settings={k: settings[k] for k in
         ("enemy_scaling", "retry_wave", "coop_mode_toggled", "endless_mode_toggled", "version", "fullscreen")},
         seed=args.seed, character=args.character, restart=args.restart, auto_start=args.auto_start,
         from_difficulty=args.from_difficulty, from_weapon=args.from_weapon or args.pick_character,
         pick_character=args.pick_character,
         trajectory=not args.no_trajectory, require_borderless=args.require_borderless,
         controller="flint_joint_strike",candidate="strike1:joint",shop_controller="loud_flint_shop",weapon="weapon_ghost_flint_1",weights=fingerprints, difficulty=difficulty,
         code=record_sources(output, args.profile, ("flint047/run.py", "flint047/adapter.py", "flint047/rules.py", "flint047/live.cpp", "train_rounded.py", "v4/streamer_projectiles.py", "v4/rounded_menu.py", "v4/rounded_loadout.py",
                                           "v4/practice/economy.py", "v4/rounded_verify.py", "v4/d5_report.py",
                                           "src/brotato_ai/ui/roster.py",
                                           "src/brotato_ai/domain/decisions.py",
                                           "v4/mod/Lifat-BrotatoRLBridge/bridge.gd",
                                           "v4/mod/Lifat-BrotatoRLBridge/manifest.json",
                                           "src/brotato_ai/ui/demon_axe.py",
                                           "src/brotato_ai/ui/entrepreneur.py",
                                           "src/brotato_ai/ui/smg_survival.py", "src/brotato_ai/control/arbiter.py",
                                           "src/brotato_ai/control/trajectory.py"))))
    if args.check:
        print("Check OK", vectorizer.observation_size)
        return
    env = BrotatoApiEnv(cfg, vectorizer=vectorizer, state_hz=24)
    env.decision_pipeline.trajectory_guard = not args.no_trajectory
    menu = D5Menu(settings_path.with_name("run_v3_0.json"), output, new_profile=True, difficulty=difficulty, restart=args.restart,
                  auto_start=args.auto_start, from_difficulty=args.from_difficulty,
                  from_weapon=args.from_weapon, pick_character=args.pick_character, character=args.character,
                  require_borderless=args.require_borderless)
    if args.dots_nightmare:
        menu.dots_shop = shop
        env.decision_pipeline.policy_fraction = .91
    env.ui_controller = menu
    env.reward_engine = ApiRewardEngine(late_wave_focus=True)
    try:
        play(env, menu, models, output)
    except Exception:
        save(output/"error.json", dict(error=traceback.format_exc(), commands=menu.commands))
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
