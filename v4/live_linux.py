"""Single-player Linux training from a random PPO policy or your own checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from brotato_ai.control.near_misses import measured_pass
from brotato_ai.training.checkpoints import load_temporal_checkpoint
from brotato_ai.ui.build_guides import record as guide_record
from v4 import coach
from v4.reward import BullTravelReward, character_reward, proposal_reward, voluntary_hold
from v4.reward_audit import RewardAudit
from v4.d5_loadout import check_opening
from v4.d5_menu import D5Menu
from v4.d5_runtime import stage
from v4.fresh_goals import OBJECTIVES
from v4.install_mod import find_default_game_directory
from v4.practice.learner import ROLLOUT, Learner
from v4.live_journal import LiveJournal
from v4.live_storage import require_space
from v4.practice.runtime import atomic_json, live_game, weights
from v4.train_temporal_hierarchical import (
    HumanAnchoredPPO,
    OfflineV4Env,
    TemporalHierarchicalActorExtractor,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "models" / "live-linux"


@contextmanager
def session_gc():
    """Exclude long-lived modules and model objects from combat GC scans.

    The loaded trainer holds over 340k tracked objects. A full scan alone
    stalls control for ~130 ms. New gameplay objects and rollout data are
    still collected normally. This does not freeze weights or game time.
    """
    if gc.get_freeze_count():
        yield
        return
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


class LiveLearner(Learner):
    """Rotate regular snapshots instead of accumulating one every minute."""

    def save(self, tag):
        super().save("latest" if tag.isdecimal() else tag)


class ArenaPlayer(LiveLearner):
    """Play with a fixed checkpoint. No rollout data or optimizer work."""

    frozen = True

    def __init__(self, *args):
        super().__init__(*args)
        self.model.policy.set_training_mode(False)
        self.model.policy.requires_grad_(False)
        self.inference_only = 0

    def observe(self, obs, decision, reward, next_obs, end, game):
        self.inference_only += 1

    def save(self, tag):
        from v4.practice.runtime import digest
        if self.steps or self.updates or weights(self.model) != self.initial:
            raise RuntimeError("Frozen arena player changed weights")
        self.latest = self.output / f"{self.name}_{tag}.zip"
        shutil.copyfile(self.source, self.latest)
        if digest(self.latest) != self.archive_sha256:
            raise RuntimeError("Arena model archive changed")

    def close(self):
        pass


class ContinuousLearner(LiveLearner):
    """Keep playing with a frozen policy during each 256-step PPO update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actor = deepcopy(self.model.policy)
        self.actor.set_training_mode(False)
        self.actor.requires_grad_(False)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo")
        self.pending = None
        self.inference_only = 0

    def commit_rollout(self, next_obs, end, game):
        assert self.pending is None
        # Copy the behaviour policy before handing the model and its buffer
        # to the worker. Never run inference on partly updated parameters.
        self.actor.load_state_dict(self.model.policy.state_dict())
        self.pending = self.worker.submit(self.train_rollout, deepcopy(next_obs), end)

    def ready(self, *, wait=False):
        if self.pending is not None:
            if not wait and not self.pending.done():
                return False
            self.pending.result()
            self.pending = None
        return True

    def predict(self, obs):
        if self.pending is None:
            return super().predict(obs)
        with torch.no_grad():
            action, value, logp = self.actor(self.actor.obs_to_tensor(obs)[0])
        return int(action.item()), value, logp

    def observe(self, obs, decision, reward, next_obs, end, game):
        if self.pending is None:
            return super().observe(obs, decision, reward, next_obs, end, game)
        # Actions taken by the frozen copy are real decisions. Keep them
        # out of the next, updated policy's on-policy rollout.
        self.inference_only += 1
        self.start = True

    def close(self):
        try:
            self.ready(wait=True)
        finally:
            self.worker.shutdown(wait=True)


def bootstrap(path, seed):
    """Initialize the V4 architecture without PPO weights or demonstrations."""
    model = HumanAnchoredPPO(
        "MlpPolicy",
        OfflineV4Env(),
        seed=seed,
        device="cpu",
        n_steps=ROLLOUT,
        batch_size=64,
        n_epochs=4,
        gamma=0.995,
        gae_lambda=0.95,
        learning_rate=1e-4,
        ent_coef=0.01,
        bc_coefficient=0.0,
        bc_batches=0,
        policy_kwargs={
            "features_extractor_class": TemporalHierarchicalActorExtractor,
            "net_arch": {"pi": [], "vf": [128, 64]},
            "share_features_extractor": False,
        },
    )
    model.save(path)
    return weights(model)


def game_effects(settings):
    """Use the game's built-in effects and music in the isolated marathon."""
    settings.update(visual_effects=True, streamer_mode_tracks=True, legacy_tracks=False)
    volume = settings.setdefault("volume", {})
    for channel in ("master", "sound", "music"):
        if not volume.get(channel):
            volume[channel] = .5


def prepare_profile(source, profile, *, new_profile=False, audio=False):
    """Copy settings only for a new profile. Never restore a run in progress."""
    saves = list(source.glob("765*/save_v3_2.json"))
    if len(saves) != 1:
        raise RuntimeError("Expected one Steam profile with save_v3_2.json")
    save = saves[0]
    player = profile / save.parent.name
    player.mkdir(mode=0o700)
    data = json.loads(save.with_name("settings.json").read_bytes())
    data["settings"].update(
        endless_mode_toggled=False,
        coop_mode_toggled=False,
        fullscreen=False,
        pause_on_focus_lost=False,
        mute_on_focus_lost=False,
        retry_wave=False,
        enemy_scaling={"damage": 1, "health": 1, "speed": 1},
    )
    if new_profile and audio:
        game_effects(data["settings"])
    else:
        data["settings"].setdefault("volume", {})["music"] = 0.0
    atomic_json(player / "settings.json", data)
    if not new_profile:
        shutil.copy2(save, player / save.name)
    return player / "run_v3_2.json"


@contextmanager
def session(folder, output, audio, *, new_profile=False, saved=None, character=None, objective=None):
    game = find_default_game_directory()
    if not game or not (game / "Brotato.x86_64").is_file():
        raise RuntimeError("Install native Linux Brotato through Steam first.")
    workshop = game.parents[1] / "workshop/content/1942280/3741034628"
    if not workshop.is_dir():
        raise RuntimeError(
            "Missing subscribed Workshop slot 3741034628 for the isolated bridge"
        )
    app = stage(game, folder, workshop.name)
    profile = folder / "profile/Brotato"
    run = prepare_profile(Path.home() / ".local/share/Brotato", profile,
                          new_profile=new_profile, audio=audio)
    if new_profile and objective == "recycle":
        # Use the native single-click setting only for the isolated inventory
        # run. A signal by itself cannot keep a hold-to-recycle timer active.
        settings_path = run.with_name("settings.json")
        settings = json.loads(settings_path.read_bytes())
        settings["settings"]["holding_button"] = False
        atomic_json(settings_path, settings)
    if saved:
        source = saved / "match-001/profile/Brotato" / run.parent.name
        for name in ("save_v3_2.json", "run_v3_2.json"):
            shutil.copy2(source / name, run.parent / name)
    env = dict(
        os.environ,
        vblank_mode="0",
        XDG_DATA_HOME=str(profile.parent),
        SteamAppId="1942280",
        SteamGameId="1942280",
        BROTATO_FRESH_TRAINING="1",
        BROTATO_COMBAT_EVENTS=str((output / "combat-events.jsonl").resolve()) if new_profile else "",
        BROTATO_POLL_AT_MOVEMENT=os.getenv("BROTATO_POLL_AT_MOVEMENT", "1" if new_profile else "0"),
        BROTATO_SOLDIER_TAPS="1" if new_profile and character == "character_soldier" else "0",
        BROTATO_GAME_MIX="1" if new_profile and audio else "0",
        BROTATO_TRAINING_INVENTORY="1" if objective == "recycle" else "0",
        BROTATO_EVAL_NO_RETRY="0",
    )
    cmd = [
        str(app / "Brotato.x86_64"),
        "--enable-mods",
        "--windowed",
        "--resolution",
        "1920x1080",
    ]
    font = Path.home() / ".local/share/fonts/brotato-wqy-zenhei.ttc"
    if font.is_file() and env.get("BROTATO_HUD", "1") != "0":
        from v4.d5_loadout import LABEL, PROFILES, DEMON
        from v4.marathon_progress import progress

        won, total = progress(ROOT / "models/live-linux", LABEL)
        if saved:
            from v4.fresh_progress import five_star
            won = len(five_star(saved))
        elif new_profile:
            won = 0
        env.update(BROTATO_HUD_FONT=str(font), BROTATO_HUD_WON=str(won),
                   BROTATO_HUD_TOTAL=str(total))
        main = PROFILES[character].stat if character in PROFILES else (
            "melee_damage" if character == DEMON else "ranged_damage")
        if objective == "workshop":
            main = "engineering"
        if character in ("character_bull", "character_beast_master"):
            main = "hp_regeneration"
        if new_profile and saved and not objective:
            # Keep the combat stat column relevant to the new loadouts.
            # The older roster default for these characters was a gun.
            if character in ("character_baby", "character_chunky", "character_lich"):
                main = "melee_damage"
            if character in ("character_jack", "character_artificer", "character_vagabond"):
                main = "elemental_damage"
            if character == "character_technomage":
                main = "engineering"
        env["BROTATO_HUD_STAT"] = main
    if audio:
        from tools.launch.obs_linux import SINK, ensure_sink

        ensure_sink()
        env["PULSE_SINK"] = SINK
    cmd.extend(["--audio-driver", "PulseAudio" if audio else "Dummy"])
    with (output / "game.log").open("wb") as log:
        proc = subprocess.Popen(
            cmd, cwd=app, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Game exited during startup. Check game.log")
                evidence = profile / "logs/modloader.log"
                if evidence.exists():
                    lines = evidence.read_text(errors="replace")
                    if "Bridge ready on 127.0.0.1:4242" in lines:
                        print("Isolated profile and local bridge confirmed", flush=True)
                        yield run
                        return
                time.sleep(0.5)
            raise RuntimeError(
                "Bridge was not confirmed in the isolated profile. Check game.log"
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            evidence = profile / "logs/modloader.log"
            if new_profile:
                shutil.copytree(run.parent, output / "profile" / "Brotato" / run.parent.name)
            if evidence.is_file():
                shutil.copyfile(evidence, output / "modloader.log")


def roster_counts(state):
    """Report the spawner separately from the nearest 64 detailed enemies."""
    counters = state.get("counters", {})
    keys = ("roster_count", "peak_roster", "observed_arrivals", "pending_removal", "peak_before_death_signal")
    return {k: counters[k] for k in keys if k in counters}


def closing_sample(state):
    """Measure wallet changes before the end reward or shop purchases."""
    wave = state["wave"]
    left = wave.get("time_left")
    if state.get("phase") != "combat" or left is None or not 0 < left <= 5:
        return None
    player = state["player"]
    pos = player.get("position") or {}
    if not isinstance(pos, dict) or not all(k in pos for k in ("x", "y")):
        return None

    def nearby(actor, radius):
        p = actor.get("position") or {}
        return (isinstance(p, dict) and "x" in p and "y" in p
                and (pos["x"]-p["x"])**2 + (pos["y"]-p["y"])**2 < radius**2)

    # Enemy cleanup can raise the counter after the timer reaches zero.
    # Keep the in-combat value alongside the wallet, so a low-income wave
    # can be checked for surviving enemies as well as uncollected drops.
    counters = state.get("counters", {})
    enemies = [e for e in state.get("enemies", ()) if not e.get("dead")]
    drops = [d for d in state.get("pickups", ()) if d.get("category") == "material"]
    return dict(wave=wave["number"], seconds_left=left, hp=player["health"],
                materials=counters.get("materials"), combat_kills=counters.get("kills"),
                visible_enemies=len(enemies), visible_drops=len(drops),
                close_enemies=sum(nearby(e, 160) for e in enemies),
                close_drops=sum(nearby(d, 300) for d in drops), **roster_counts(state))


def hp_gain(before, after):
    """Net positive HP observed between steps, discounting maximum HP changes."""
    if (before.get("phase") != "combat" or after.get("phase") != "combat"
            or before["wave"]["number"] != after["wave"]["number"]):
        return 0.
    old, new = before["player"], after["player"]
    increase = (new.get("max_health") or 0) - (old.get("max_health") or 0)
    return max(0., new["health"]-old["health"]-max(0., increase))


def combat_measurement(state):
    """One small reading per status interval, while the wave is active."""
    if state.get("phase") != "combat" or not (state["wave"].get("time_left") or 0) > 0:
        return None
    player, combat = state["player"], state.get("combat") or {}
    point = player.get("position") or {}
    if "x" not in point or "y" not in point:
        return None
    def dist(obj):
        pos = obj["position"]
        return round(((pos["x"]-point["x"])**2 + (pos["y"]-point["y"])**2)**.5, 1)

    enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    elites = [dict(runtime_id=e.get("runtime_id"), id=e.get("id"), hp=e.get("health"),
                   max_hp=e.get("max_health"), distance=dist(e),hit=e.get("contact_damage"))
              for e in enemies if e.get("is_elite") or e.get("is_boss") or e.get("boss_roster")]
    keys = ("id", "damage", "cooldown_frames", "cooldown_duration", "cooldown_remaining", "cooldown_seconds",
            "projectiles", "piercing", "crit_piercing", "crit_chance", "crit_damage", "range", "ready")
    arena = state.get("arena") or {}
    # Hits alone don't show packs avoided for an entire wave. Keep a
    # bounded sample for review, separate from the learned observation.
    field = []
    reserve = []
    for e in sorted(enemies, key=dist)[:64]:
        velocity = e.get("velocity") or {}
        if len(field) >= 12 or dist(e) > 520.:
            reserve.append([e.get('runtime_id'), e.get('id'),
                            round(e['position']['x']-point['x'],1),round(e['position']['y']-point['y'],1),
                            round(velocity.get('x') or 0,1),round(velocity.get('y') or 0,1),
                            e.get('health'),e.get('radius'),e.get('contact_damage')])
            continue
        field.append(dict(id=e.get("id"), runtime_id=e.get("runtime_id"),
                          dx=round(e["position"]["x"]-point["x"], 1),
                          dy=round(e["position"]["y"]-point["y"], 1),
                          vx=round(velocity.get("x") or 0, 1), vy=round(velocity.get("y") or 0, 1),
                          hp=e.get("health"), hit=e.get("contact_damage"),
                          radius=e.get("radius"), charging=bool(e.get("is_charging")),
                          attacking=bool(e.get("is_attacking"))))
    cash = [x for x in state.get("pickups", ()) if x.get("category") == "material" and x.get("position")]
    coins = [[round(d["position"]["x"]-point["x"], 1), round(d["position"]["y"]-point["y"], 1),
              d.get("material_value") or 1] for d in sorted(cash, key=dist)[:12] if dist(d) < 350.]
    shots = [e for e in state.get("projectiles", ()) if e.get("hostile", True)
             and not e.get("dead") and e.get("position") and dist(e) <= 390]
    # Count stationary blasts separately for post-game checks. A scene
    # name alone does not establish who fired it. Keep the original
    # hostile count and the movement controller's inputs unchanged.
    blasts = [e for e in shots if e.get("id") == "res://projectiles/explosion.tscn"]
    observed = [e for e in shots if e.get("id") != "res://projectiles/explosion.tscn"]
    # Offline replay needs simultaneous warnings, including misses. Keep
    # their geometry separate from the live observation and action pipeline.
    attack_shapes=[]
    for a in sorted((i for i in state.get('attack_indicators',()) if i.get('position')),key=dist)[:32]:
        v=a.get('velocity') or {}
        if a.get('slash_frames') or a.get('shape')=='circle':
            attack_shapes.append([a['position']['x']-point['x'],a['position']['y']-point['y'],
                                  v.get('x') or 0,v.get('y') or 0,a.get('rotation') or 0,
                                  a.get('time_to_activate') or 0,a.get('duration') or .12,
                                  a.get('radius') or 0])
    incoming = []
    for e in sorted(observed, key=dist)[:6]:
        v = e.get("velocity") or {}
        incoming.append(dict(id=e.get("id"), runtime_id=e.get("runtime_id"), owner=e.get("owner_id"),
                             distance=dist(e), damage=e.get("observed_damage"), radius=e.get("radius"),
                             dx=round(e["position"]["x"]-point["x"], 1),
                             dy=round(e["position"]["y"]-point["y"], 1),
                             vx=v.get("x"), vy=v.get("y")))
    # Log nearby tower coverage even in intervals without a health loss.
    # Keep both samples bounded and independent of the learned input.
    posts = sorted(state.get("turrets") or (), key=lambda t: dist({"position": t}))
    tower_offsets = [[round(t["x"]-point["x"], 1), round(t["y"]-point["y"], 1)]
                     for t in posts[:12]]
    trees = sorted(state.get("trees") or (), key=lambda t: dist({"position": t}))
    tree_offsets = [[round(t["x"]-point["x"], 1), round(t["y"]-point["y"], 1)]
                    for t in trees[:6]]
    return dict(wave=state["wave"]["number"], left=state["wave"]["time_left"], tick=state.get("tick"),
                time=state.get("published_at_ms"), hp=player["health"], max_hp=player.get("max_health"),
                x=round(point["x"], 1), y=round(point["y"], 1),
                width=arena.get("width"), height=arena.get("height"),
                additional_shots=state.get("additional_shots"),
                speed=combat.get("move_speed"), enemies=len(enemies), elites=elites,
                speed_source=combat.get("move_speed_source"),
                nearby=field, nearby_materials=coins, warnings=len(state.get("attack_indicators") or ()),
                attack_shapes=attack_shapes, reserve=reserve,
                material_field=[[round(d['position']['x']-point['x'],1),
                                 round(d['position']['y']-point['y'],1),d.get('material_value') or 1]
                                for d in sorted(cash,key=dist)[:32]],
                nearby_shots=len(shots), nearby_explosions=len(blasts), incoming=incoming,
                explosion_sources=[e.get("owner_id") or "" for e in blasts[:4]],
                tactic_items=combat.get("tactic_items", {}),
                aura_pets=[dict(id=t.get("id"), distance=dist(t)) for t in combat.get("aura_pets", ())
                           if t.get("position")],
                fruit=sum(p.get("id") == "consumable_fruit" for p in state.get("pickups", ())),
                turrets=len(posts), trees=len(state.get("trees") or ()), tower_offsets=tower_offsets,
                nearest_turret=dist({"position": posts[0]}) if posts else None,
                tree_offsets=tree_offsets,
                nearest_tree=dist({"position": trees[0]}) if trees else None,
                nearest=min(map(dist, enemies), default=None), stats=combat.get("hud_stats", {}),
                kills=state["counters"].get("kills"), wallet=state["counters"].get("materials"),
                **roster_counts(state),
                drops=sum(x.get("category") == "material" for x in state.get("pickups", ())),
                weapons=[{k: w[k] for k in keys if k in w} for w in combat.get("weapons", ())])


def split_sample(state, action, *, follow=False):
    """Compact trace of Spawner deaths and the Junkies seen nearby.

    The bridge only reports actual death signals. A change of nearest
    targets or a jump in the generic counter is insufficient evidence.
    """
    wave = state.get("wave") or {}
    if (state.get("phase") != "combat" or (wave.get("number") or 0) < 14
            or (wave.get("time_left") or 0) <= 0):
        return None
    deaths = state.get("split_deaths") or ()
    here = [(e["runtime_id"], int(e["position"]["x"]), int(e["position"]["y"]))
            for e in state.get("enemies", ()) if e.get("id") == "junkie"
            and e.get("runtime_id") and e.get("position") and not e.get("dead")]
    pos = state["player"].get("position")
    if not pos or not (follow or here or deaths):
        return None
    guns = (state.get("combat") or {}).get("weapons") or ()
    counters = state.get("counters") or {}
    return dict(wave=wave["number"], left=wave["time_left"], tick=state.get("tick"),
                x=int(pos["x"]), y=int(pos["y"]), action=int(action) if action is not None else None,
                hp=state["player"].get("health"), deaths=deaths, targets=here,
                range=max((g.get("range") or 0 for g in guns), default=0),
                wallet=counters.get("materials"), roster=counters.get("roster_count"),
                warnings=len(state.get("attack_indicators") or ()))


def contact_sample(before, now):
    """Record new hurtbox overlaps even when there is no net HP loss.

    The bridge repeats each contact for up to 180 ms. Match against the
    previous snapshot, keeping simultaneous contacts together. Neither the
    cause of damage nor an individual dodge is observable from this signal.
    """
    contacts = now.get("contacts")
    if (not contacts or before.get("phase") != "combat" or now.get("phase") != "combat"
            or before.get("session") != now.get("session")
            or before["wave"]["number"] != now["wave"]["number"]):
        return None
    seen = {(c.get("time"), c.get("runtime_id")) for c in before.get("contacts") or ()}
    new = []
    for c in contacts:
        key = c.get("time"), c.get("runtime_id")
        if None in key or key in seen:
            continue
        new.append(dict(time=key[0], runtime_id=key[1], id=c.get("id")))
        seen.add(key)
    if not new:
        return None
    a, b = before["player"], now["player"]
    return dict(wave=now["wave"]["number"], tick=now.get("tick"), contacts=new,
                start_ms=before.get("published_at_ms"), end_ms=now.get("published_at_ms"),
                hp_before=a.get("health"), hp_after=b.get("health"),
                cap_before=a.get("max_health"), cap_after=b.get("max_health"))


def damage_event(recent, now):
    """Save a short movement trace only for HP lost during the same wave."""
    before = recent[-1][0]
    if (before.get("phase") != "combat" or before["wave"]["number"] != now["wave"]["number"]
            or (now.get("phase") != "combat" and not now.get("dead"))):
        return None
    old, new = before["player"], now["player"]
    lost = old["health"] - new["health"]
    if lost <= 0 or (not now.get("dead") and (old.get("max_health") or 0) > (new.get("max_health") or 0)):
        return None

    def nearby(actors, pos):
        def sqdist(a):
            v = a.get("position") or {}
            if not isinstance(v, dict) or not isinstance(pos, dict):
                return float("inf")
            return sum(((v.get(k) or 0) - (pos.get(k) or 0))**2 for k in ("x", "y"))
        keys = ("id", "position", "velocity", "radius", "runtime_id", "is_attacking",
                "is_boss", "is_elite", "is_charging", "movement_type", "health", "hostile", "observed_damage",
                "max_health", "contact_damage", "boss_roster", "owner_id", "owner_runtime_id",
                "forecast_velocity")
        return [{k: a[k] for k in keys if k in a} for a in sorted(actors, key=sqdist)[:6]]

    frames = []
    for state, action in recent:
        if state["wave"]["number"] != now["wave"]["number"]:
            continue
        pos = state["player"].get("position") or {}
        # A once-per-second combat sample can be a full reload away.
        # Preserve only the size and base damage of the ready volley.
        weapons = (state.get("combat") or {}).get("weapons") or ()
        ready = [w for w in weapons if w.get("ready") and not w.get("is_reloading")]
        frames.append(dict(tick=state.get("tick"), time=state.get("published_at_ms"),
                           physics_frame=state.get("physics_frame"), physics_hz=state.get("physics_hz"),
                           player=state["player"], action=action,
                           ready_count=len(ready), ready_damage=sum(w.get("damage") or 0 for w in ready),
                           additional_shots=state.get("additional_shots"),
                           enemy_count=len(state.get("enemies") or ()),
                           ranged_count=(state.get("combat") or {}).get("ranged_count"),
                           enemies=nearby(state.get("enemies") or [], pos),
                           projectiles=nearby(state.get("projectiles") or [], pos),
                           warnings=state.get("attack_indicators")))
    return dict(wave=now["wave"]["number"], seconds_left=before["wave"].get("time_left"),
                after_left=now["wave"].get("time_left"),
                contacts=now.get("contacts", []), time=now.get("published_at_ms"),
                tick=now.get("tick"), position=new.get("position"),
                health=new["health"], lost=lost, arena=before.get("arena"),
                speed=(before.get("combat") or {}).get("move_speed"), frames=frames)


def firing_window(state):
    """Count guns with an observed target in range, including the ready subset.

    Uses center distance and ignores future aim or intervening actors. A ready
    gun does not imply that staying put long enough to shoot is safe.
    """
    combat = state.get("combat") or {}
    if combat.get("character_id") != "character_soldier":
        return None, None
    guns = combat.get("weapons") or ()
    player = (state.get("player") or {}).get("position")
    if not player or not guns or any(w.get("range") is None or w.get("ready") is None for w in guns):
        return None, None
    nearest = min(((p["x"]-player["x"])**2 + (p["y"]-player["y"])**2
                   for e in state.get("enemies") or ()
                   if not e.get("dead") and (p := e.get("position"))), default=float("inf"))
    targets = [w for w in guns if w["range"] >= 0 and w["range"]**2 >= nearest]
    return len(targets), sum(bool(w["ready"] and not w.get("is_reloading")) for w in targets)


def control_timing(before, after, info, prediction_us):
    """Pair one input with its first physics read. Ignore old bridges and shop transitions.

    All *_ms timestamps are from the game's monotonic clock. The trainer
    reports elapsed durations only. Neither clock is subtracted from the other.
    """
    timing = after.get("action_timing")
    if (not timing or len(timing) not in (5, 7) or before.get("phase") != "combat"
            or after.get("phase") != "combat"
            or before.get("session") != after.get("session")
            or before["wave"]["number"] != after["wave"]["number"]
            or info.get("sent_sequence") != after.get("sequence")
            or info.get("applied_action") != timing[0]):
        return None
    action, accepted_frame, accepted_ms, read_frame, read_ms = timing[:5]
    early, in_physics = timing[5:] if len(timing) == 7 else (False, None)
    stamp = before.get("published_at_ms", -1)
    frame = before.get("physics_frame", -1)
    start = before.get("bridge_eligible_at_ms", -1)
    if not (0 <= start <= stamp <= accepted_ms <= read_ms <= after["published_at_ms"]
            and 0 <= frame <= accepted_frame <= read_frame <= after["physics_frame"]):
        return None
    start_pos = before.get("player", {}).get("position")
    end_pos = after.get("player", {}).get("position")
    def delta(axis):
        return end_pos[axis] - start_pos[axis] if start_pos and end_pos else None

    stages = before.get("bridge_profile_ms") or {}
    in_range, ready = firing_window(before)
    return dict(wave=before["wave"]["number"], tick=before["tick"], action=action,
                sequence=after["sequence"], frame=frame, start_ms=start, published_ms=stamp,
                accepted_frame=accepted_frame, accepted_ms=accepted_ms,
                read_frame=read_frame, read_ms=read_ms, physics_hz=before["physics_hz"],
                next_ms=after["published_at_ms"], next_frame=after["physics_frame"],
                early=early, in_physics=in_physics, dx=delta("x"), dy=delta("y"),
                forecast_s=info.get("input_delay_s"),
                in_range=in_range, ready=ready, source=info.get("hazard_source"),
                stop_exit=after.get("stop_exit", 0), released_at=after.get("released_at", -1),
                projectile_ms=stages.get("projectile_export"), phase_ms=stages.get("phase_detection"),
                combat_ms=stages.get("combat_and_ui"), enemies_ms=stages.get("enemy_export"),
                prediction_us=prediction_us,
                pre_route_us=info.get("pre_route_us"),
                decision_us=info["decision_us"], decision_to_wire_us=info["decision_to_wire_us"],
                speed=(before.get("combat") or {}).get("move_speed"),
                speed_source=(before.get("combat") or {}).get("move_speed_source"),
                enemies=before.get("counters", {}).get("roster_count"),
                # Capture both endpoints. Skipped timing pairs must not
                # attribute their material changes to the next movement.
                wallet=before.get("counters", {}).get("materials"),
                next_wallet=after.get("counters", {}).get("materials"),
                risk=info.get("hazard_applied_risk"),
                requested_risk=info.get("hazard_requested_risk"),
                hp=before.get("player", {}).get("health"),
                next_hp=after.get("player", {}).get("health"),
                kills=before.get("counters", {}).get("kills"),
                next_kills=after.get("counters", {}).get("kills"),
                event_seq=before.get("combat_event_seq"),
                next_event_seq=after.get("combat_event_seq"),
                projectiles=len(before.get("projectiles") or ()))


def slow_stages(marks, end, cpu_end):
    """Break down a single preceding slow interval, in microseconds."""
    cpu_start, *wall = marks
    stages = ("events_us", "rollout_us", "timing_log_us", "status_us", "next_loop_us")
    parts = {name: (stop-start)//1000
             for name, start, stop in zip(stages, wall, wall[1:]+[end], strict=True)}
    parts["thread_cpu_us"] = (cpu_end-cpu_start)//1000
    return parts


def train(game, menu, learner, output, limit):
    with LiveJournal() as journal:
        reason = _train(game, menu, learner, output, limit, journal)
    atomic_json(output / "io-timing.json", journal.metrics)
    return reason


def _train(game, menu, learner, output, limit, journal):
    obs, _ = game.reset()
    state = game.last_state
    if getattr(menu, "saved", None):
        if state["phase"] != "combat" or state["wave"]["number"] != menu.saved_wave:
            raise RuntimeError("Unexpected resumed wave")
        shutil.copy2(menu.saved / "match-001/opening.json", output / "opening.json")
        print("Resumed wave", menu.saved_wave, flush=True)
    elif state["phase"] != "combat" or state["wave"]["number"] != 1:
        raise RuntimeError("Expected a fresh wave 1")
    else:
        equipped = [
            w["id"] for w in menu.setup_views["DifficultySelection"]["build"]["weapons"]
        ]
        check_opening(state["combat"], menu.character, equipped)
        atomic_json(output / "opening.json", {"choices": menu.starts, "weapon": equipped})
        print("Training started", menu.character, equipped, flush=True)
    start = time.monotonic()
    overrides = 0
    eligible = released = 0
    universal_total = character_total = 0.
    audit = RewardAudit(ROLLOUT)
    bull_travel = BullTravelReward() if menu.character == "character_bull" else None
    held_frames = 0
    proposal_total = 0.
    live_steps = 0
    continuous = isinstance(learner, ContinuousLearner)
    frozen = getattr(learner, "frozen", False)
    total = 0.0
    large = getattr(learner, "boss_lab", None)
    last_wave = 0
    focus, rate = ("frozen", 0.) if frozen else ("base", 1e-4)
    shaping = 0.0
    recent = deque(maxlen=7)
    seen_passes = deque(maxlen=128)
    close_call = None
    damage_events = 0
    recovered = 0.
    closing_bucket = None
    split_wave, split_until = None, None
    timings = []
    state_us = previous_end = None
    work_marks = None
    while True:
        if getattr(menu,"capture_process",None) and menu.capture_process.poll() is not None:
            raise RuntimeError("Marathon recorder stopped")
        trainable = not frozen and (not continuous or learner.ready())
        if getattr(learner, "movement_budget", False):
            game.decision_pipeline.policy_fraction = .91
        if trainable and learner.steps % ROLLOUT == 0 and hasattr(learner, "model"):
            new = coach.tune(learner, output, live_steps)
            if new != (focus, rate):
                focus, rate = new
                print("Coach applied", learner.steps, focus, rate, flush=True)
        # Distinguish time scheduled on the inference thread from wall time,
        # and flag overlap with collections or training without changing either.
        collections = gc.get_stats()
        cpu_start = time.thread_time_ns()
        predict_start = time.perf_counter_ns()
        if large is not None:
            prev = (recent[-1][1] if recent and recent[-1][0]["wave"]["number"] == state["wave"]["number"] else 0)
            decision = large.predict(state, prev or 0)
        else:
            decision = learner.predict(obs)
        prediction_us = (time.perf_counter_ns() - predict_start) // 1000
        prediction_cpu_us = (time.thread_time_ns()-cpu_start)//1000
        collected = [i for i, row in enumerate(gc.get_stats())
                     if row["collections"] != collections[i]["collections"]]
        after, reward, done, truncated, info = game.step(decision[0])
        step_end = time.perf_counter_ns()
        work_cpu_start = time.thread_time_ns()
        recorded = state
        if large is not None and large.shot_velocities:
            # Keep the bridge readings intact for the shared movement pipeline.
            recorded = dict(state, projectiles=[
                dict(shot, forecast_velocity=large.shot_velocities[shot["runtime_id"]])
                if shot.get("runtime_id") in large.shot_velocities else shot
                for shot in state["projectiles"]])
        recent.append((recorded, info.get("applied_action")))
        if timing := control_timing(state, game.last_state, info, prediction_us):
            # The preceding step delivered the observation used by this command.
            # Time from receipt through normalization, reward and vectorization,
            # then time spent on logging, rollout maintenance and diagnostics.
            timing["state_us"] = state_us
            timing["prediction_cpu_us"] = prediction_cpu_us
            timing["prediction_gc"] = max(collected, default=-1)
            timing["predict_during_update"] = continuous and not trainable
            bookkeeping_us = ((predict_start-previous_end)//1000 if previous_end is not None else None)
            timing["bookkeeping_us"] = bookkeeping_us
            # Only store a breakdown for a gap longer than one physics step.
            # Never run the breakdown on the path to the current decision.
            timing["slow_bookkeeping"] = (
                slow_stages(work_marks, predict_start, cpu_start)
                if work_marks is not None and bookkeeping_us > 16666 else None)
            timings.append(timing)
        previous_end = step_end
        received = getattr(game, "state_received_ns", None)
        state_us = ((step_end-received)//1000 if received is not None
                    and state["wave"]["number"] == game.last_state["wave"]["number"] else None)
        state = game.last_state
        if recent[-1][0]["wave"]["number"] != state["wave"]["number"]:
            recovered = 0.
            close_call = None
        if event := measured_pass(recent, state, seen_passes):
            journal.append(output / "near-misses.jsonl", event)
            close_call = event
        recovered += hp_gain(recent[-1][0], state)
        if contact := contact_sample(recent[-1][0], state):
            journal.append(output / "overlaps.jsonl", contact)
        if event := damage_event(recent, state):
            journal.append(output / "damage.jsonl", event)
            damage_events += 1
        left = state["wave"].get("time_left")
        # Keep sampling the same time interval even when all three
        # follow-up targets disappear immediately after the split.
        if left is not None and state["wave"]["number"] >= 14:
            if any(e[1] == "spawner" for e in state.get("split_deaths", ())):
                split_wave, split_until = state["wave"]["number"], left - 2.45
            follow = split_wave == state["wave"]["number"] and left >= split_until
            if sample := split_sample(state, info.get("applied_action"), follow=follow):
                journal.append(output / "spawners.jsonl", sample)
        if left is not None and 0 < left <= 5:
            bucket = state["wave"]["number"], int(left * 4)
            if bucket != closing_bucket and (sample := closing_sample(state)):
                sample["hp_regained"] = recovered
                journal.append(output / "closing.jsonl", sample)
                closing_bucket = bucket
        adjustment = 0. if frozen else coach.penalty(focus, info)
        shaping += adjustment
        observed_at = time.perf_counter_ns()
        universal = reward - adjustment
        if getattr(learner, "movement_budget", False):
            proposal = proposal_reward(recent[-1][0], info, decision[2].item())
            proposal_total += .50*proposal
            universal += proposal
            held_frames = voluntary_hold(recent[-1][0], state, info["applied_action"],
                                         decision[0], held_frames)
            specific = character_reward(recent[-1][0], state, info["applied_action"],
                                        proposed=decision[0], log_probability=decision[2].item(),
                                        held_frames=held_frames,
                                        projectile_risk=info.get("hazard_projectile_risk", 0.))
            if bull_travel is not None:
                specific += bull_travel.step(recent[-1][0], state, info)
            universal_total += .50*universal
            character_total += .40*specific
            reward = .50*universal + .40*specific
            audit.record(trainable, .50*universal, .40*specific)
        else:
            reward = universal
        learner.observe(obs, decision, reward, after, done or truncated, game)
        observed_end = time.perf_counter_ns()
        live_steps += 1
        obs = after
        overrides += int(info["safety_overridden"])
        eligible += int(info.get("policy_eligible", False))
        released += int(info.get("policy_released", False))
        total += float(reward)
        wave = int(state["wave"]["number"])
        reason = (
            "death"
            if state.get("dead")
            else "victory"
            if state.get("victory")
            else "interrupted"
            if done or truncated
            else "stop"
            if (RUNS / "stop.request").exists()
            else "budget"
            if limit and live_steps >= limit
            else None
        )
        if reason and continuous:
            learner.ready(wait=True)
        if timings and (len(timings) >= 240 or reason or wave != last_wave):
            # Bound the live buffer and keep disk I/O off the per-frame path.
            journal.append(output / "control-timing.jsonl",
                           {"columns": list(timings[0]), "rows": [list(t.values()) for t in timings]})
            timings.clear()
        diagnostics_end = time.perf_counter_ns()
        if reason or wave != last_wave or live_steps % 24 == 0:
            if sample := combat_measurement(state):
                sample["hp_regained"] = recovered
                journal.append(output / "combat.jsonl", sample)
            stats = {
                "wave": wave,
                "visible_trees": len(state.get("trees") or ()),
                "loot_enemies": sum(1 for e in state.get("enemies") or () if e.get("is_loot")),
                "hp": state["player"]["health"],
                "steps": learner.steps,
                "updates": learner.updates,
                "frozen": frozen,
                **({"movement_model": "boss_lab_large", "large_predictions": large.steps,
                    "shot_tracking": large.tracker.counts()} if large else {}),
                "reward": round(total, 3),
                "safety_overrides": overrides,
                "policy_unchanged": live_steps - overrides,
                "policy_eligible": eligible,
                "policy_released": released,
                "policy_fraction": info.get("policy_fraction", 0.),
                "universal_reward_weighted": universal_total,
                "proposal_within_universal": proposal_total,
                "character_reward_weighted": character_total,
                "hp_drops": damage_events,
                "close_pass": close_call,
                "coach_focus": focus,
                "coach_lr": rate,
                "coach_penalty": round(shaping, 5),
                "max_hp": state["player"].get("max_health"),
                "match_steps": live_steps,
                "inference_only": getattr(learner, "inference_only", 0),
                "kills": state.get("counters", {}).get("kills"),
                "materials": state.get("counters", {}).get("materials"),
                "hud_stats": (state.get("combat") or {}).get("hud_stats", {}),
                "elapsed": round(time.monotonic() - start, 2),
                "wave_left": state["wave"].get("time_left"),
                "wave_length": state["wave"].get("duration"),
                "physics_frame": state.get("physics_frame"),
                "physics_hz": state.get("physics_hz"),
                "time_scale": state.get("time_scale"),
                "outcome": reason or "training",
            }
            if stats["time_scale"] is not None and stats["time_scale"] != 1:
                raise RuntimeError("Expected normal game speed")
            if reason and getattr(learner, "movement_budget", False):
                stats["reward_audit"] = audit.finish(
                    learner.steps, learner.updates, stats["inference_only"])
            journal.status(output / "status.json", stats)
            journal.replace(
                RUNS / "overlay.txt",
                f"BOSS LAB LARGE   |   WAVE {wave}   |   INFERENCE ONLY" if large else
                f"ARENA MODEL   |   WAVE {wave}   |   INFERENCE ONLY" if frozen else
                f"AI TRAINING   |   WAVE {wave}   |   {learner.updates} PPO UPDATES"
            )
            if wave != last_wave or reason:
                print(stats, flush=True)
                journal.append(output / "waves.jsonl", stats)
                last_wave = wave
        work_marks = (work_cpu_start, step_end, observed_at, observed_end,
                      diagnostics_end, time.perf_counter_ns())
        if reason:
            return reason


def main():
    import fcntl  # Only the Linux session launcher takes a process lock.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--new-profile", action="store_true", help="Start from no unlocks on Danger 0")
    p.add_argument("--resume", type=Path, help="trusted local PPO zip")
    p.add_argument("--games", type=int, default=1)
    p.add_argument(
        "--steps",
        type=int,
        default=0,
        help="maximum steps per game, 0 for complete games",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--check", action="store_true", help="offline update and reload only"
    )
    p.add_argument(
        "--audio", action="store_true", help="enable game audio in the training copy"
    )
    p.add_argument("--continue-profile", type=Path)
    p.add_argument("--next-profile", type=Path, help="New match using a finished profile and its model")
    p.add_argument("--character", help="Unlocked character ID for the next fresh-profile game")
    p.add_argument("--danger", type=int, choices=range(7), help="Unlocked Danger level or Nightmare")
    p.add_argument("--objective", choices=OBJECTIVES, help="A character unlock to target during shopping")
    args = p.parse_args()
    if args.continue_profile and args.next_profile:
        p.error("Choose either continuation or a new match")
    saved = args.continue_profile or args.next_profile
    if (args.character is not None or args.danger is not None or args.objective) and not args.next_profile:
        p.error("Use --next-profile to select a character or difficulty")
    character = args.character or "character_well_rounded"
    if saved:
        saved = saved.resolve(strict=True)
        if saved.parent != RUNS or args.resume or args.new_profile or args.games != 1 or args.check or os.getenv("BROTATO_MARATHON") == "1":
            p.error("Select one local saved training profile")
        prior_state = json.loads((saved/"session.json").read_bytes())["state"]
        if prior_state not in (("death", "victory") if args.next_profile else ("stop", "error")):
            p.error("Profile outcome does not match the requested start mode")
        if args.continue_profile:
            from v4.fresh_progress import resumable_shop
            character, args.danger, args.objective = resumable_shop(saved)
        args.resume = saved / "policy_final.zip"
        if args.next_profile:
            from v4.fresh_progress import progress
            levels, _ = progress(saved)
            if character not in levels or (args.danger or 0) > levels[character]:
                p.error("Character or difficulty is locked on this saved profile")
    if args.new_profile and (args.resume or args.games != 1 or os.environ.get("BROTATO_MARATHON") == "1"):
        p.error("New profiles start with a single untrained game")
    if args.games < 1 or args.steps < 0:
        p.error("Use positive games and nonnegative steps")
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = (RUNS / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not args.check and (RUNS / "stop.request").exists():
        raise SystemExit("Remove models/live-linux/stop.request to start a new session")
    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            initial = bootstrap(folder / "initial.zip", args.seed)
            agent = Learner("test", folder / "initial.zip", folder)
            assert agent.initial == initial

            class Stub:
                def set_training_paused(self, flag):
                    self.paused = flag

            game = Stub()
            x = np.zeros(agent.model.observation_space.shape, np.float32)
            for i in range(ROLLOUT):
                agent.observe(x, agent.predict(x), 0.01 * (i % 5), x, False, game)
            assert not game.paused and agent.previous != initial
            assert (
                weights(load_temporal_checkpoint(agent.latest, device="cpu"))
                == agent.previous
            )
            print("Offline PPO update and checkpoint reload passed")
        return

    require_space(RUNS.parent)

    def stop_signal(_signum, _frame):
        (RUNS / "stop.request").touch()

    signal.signal(signal.SIGTERM, stop_signal)
    for key in ("BROTATO_V4_HOST", "BROTATO_V4_PORT"):
        os.environ.pop(key, None)
    output = Path(
        tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=RUNS)
    )
    print("Training folder:", output, flush=True)
    source = args.resume.resolve(strict=True) if args.resume else output / "initial.zip"
    if not args.resume:
        bootstrap(source, args.seed)
    continuous = bool(args.audio and (args.new_profile or saved))
    cls = ContinuousLearner if continuous else LiveLearner
    learner = cls("policy", source, output)
    # Isolate character-specific arena models from the shared profile.
    # Keep the regular learner untouched and verify both checkpoints on exit.
    carry = None
    trial = None
    specialist = {"character_bull": "bull", "character_streamer": "streamer"}.get(character)
    request = RUNS / f"{specialist}-arena-once.json"
    active_player = RUNS / f"{specialist}-arena-active.json"
    consume_request = False
    if saved and specialist and args.danger == 5 and not args.steps:
        spec = None
        if args.next_profile and request.is_file():
            pending = json.loads(request.read_bytes())
            if pending["parent"] == saved.name:
                spec = pending
                consume_request = True
        if spec is None and active_player.is_file():
            spec = json.loads(active_player.read_bytes())
            if spec["mode"] != "arena_only":
                raise RuntimeError("Expected a frozen specialist model")
        if spec is not None:
            from v4.practice.runtime import digest
            candidate = ROOT / "models/arena/continuous-10m/bull.zip"
            if spec.get("mode") in ("alternate", "arena_only"):
                candidate = (ROOT / spec["checkpoint"]).resolve(strict=True)
                if not (candidate.is_relative_to((ROOT/"models/arena").resolve()) or
                        (candidate.parent.parent == RUNS and candidate.name == "arena_final.zip")):
                    raise RuntimeError("Expected a local specialist checkpoint")
            if specialist == "streamer" and (spec.get("mode") != "arena_only" or
                    not candidate.is_relative_to((ROOT/"models/arena/streamer").resolve())):
                raise RuntimeError("Expected a frozen Streamer model")
            if (digest(candidate) != spec["sha256"] or
                    learner.initial != json.loads((saved/"integrity.json").read_bytes())["final"]):
                raise RuntimeError("Arena trial source mismatch")
            carry = learner
            if spec.get("mode") == "arena_only":
                if not candidate.is_relative_to((ROOT/"models/arena").resolve()):
                    raise RuntimeError("Expected a numerical arena model")
                learner = ArenaPlayer("arena", candidate, output)
                learner.archive_sha256 = spec["sha256"]
            else:
                learner = cls("arena", candidate, output)
            trial = dict(source=str(candidate), sha256=spec["sha256"], initial=learner.initial,
                         mode=spec.get("mode", "one_match"), carry_forward=carry.initial)
            if spec.get("reward_parameters"):
                trial["offline_reward_parameters"] = spec["reward_parameters"]
            if specialist == "streamer":
                from v4.streamer_shop import freeze
                trial["shop"] = freeze(ROOT, output)
                large_request = RUNS / "streamer-large-once.json"
                if args.next_profile and large_request.is_file():
                    params = json.loads(large_request.read_bytes())
                    if params["parent"] == saved.name:
                        from v4.streamer_large import StreamerLarge
                        learner.boss_lab = StreamerLarge(ROOT, output, params)
                        trial["movement"] = learner.boss_lab.meta
                        large_request.rename(output / "streamer-large-request.json")
            print(specialist, "arena branch", trial, flush=True)
    frozen = getattr(learner, "frozen", False)
    learner.movement_budget = bool(args.new_profile or saved)
    # The repo's specialist rates target fine tuning. This is a new general policy.
    torch.manual_seed(args.seed + learner.model.num_timesteps)
    if not frozen:
        learner.model.learning_rate = 1e-4
        learner.model.lr_schedule = lambda _: 1e-4
        learner.model.ent_coef = 0.01
    atomic_json(
        output / "config.json",
        {
            "continued_from": saved.name if saved else None,
            "overlap_tracking": True,
            "new_match": bool(args.next_profile),
            "character": character,
            "danger": args.danger,
            "objective": args.objective,
            "objective_text": OBJECTIVES.get(args.objective),
            "guide": guide_record(character, args.danger, args.objective) if (args.new_profile or saved) else None,
            "new_profile": args.new_profile,
            "seed": args.seed,
            "source": str(source),
            "initial": (carry or learner).initial,
            **({"arena_trial": trial} if trial else {}),
            "games": args.games,
            "steps": args.steps,
            "rollout": ROLLOUT,
            "background_updates": continuous and not frozen,
            "inference_only": frozen,
            "movement_budget": ({"universal": .50, "character": .40, "hard_cap": .09}
                                if learner.movement_budget else None),
        },
    )
    if frozen:
        atomic_json(active_player, {key: value for key, value in spec.items() if key != "parent"})
    if consume_request:
        request.rename(output / "arena-request.json")
    elif frozen:
        atomic_json(output/"arena-request.json", dict(spec, parent=saved.name))
    atomic_json(output / "session.json", {"state": "running", "pid": os.getpid()})
    # Readers should see one complete session name, including while the
    # new game's menus are loading and combat telemetry is not yet ready.
    (RUNS / "current.tmp").write_text(output.name)
    (RUNS / "current.tmp").replace(RUNS / "current")
    marathon = os.environ.get("BROTATO_MARATHON") == "1"
    if marathon:
        from v4.marathon import roster, record, already_saved
        from v4.d5_loadout import LABEL
        if not args.audio:
            raise RuntimeError("Marathon needs the game-only sink")
        queue = [c for c in roster(RUNS if not args.steps else ROOT/"models/live-linux", LABEL) if not already_saved(c)]
        if not queue: raise RuntimeError("All characters archived")
        print("Marathon roster:",len(queue),flush=True)
    outcome = "error"
    try:
        for index in range(1, args.games + 1):
            if index > 1:
                require_space(RUNS.parent)
            outcome = "error"
            if marathon:
                if not queue:break
                character=queue.pop(0)
            match = output / f"match-{index:03d}"
            match.mkdir()
            with (
                session_gc() if continuous else nullcontext(),
                tempfile.TemporaryDirectory(dir=match) as tmp,
                session(Path(tmp) / "runtime", match, args.audio, new_profile=args.new_profile or bool(saved),
                        saved=saved, character=character, objective=args.objective) as path,
                record(match, character, path) if marathon else nullcontext() as capture,
            ):
                fresh = args.new_profile or bool(saved)
                menu = D5Menu(path, match, auto_start=not args.continue_profile, new_profile=fresh,
                              character=character, difficulty=args.danger, objective=args.objective,
                              readable_shop=fresh and args.audio)
                if trial and trial.get("shop"):
                    from v4.streamer_shop import validate as validate_shop
                    frozen_shop = json.loads((output/"shop-frozen.json").read_bytes())
                    menu.shop_weights = validate_shop(frozen_shop)
                    menu.shop_reserve_cap = frozen_shop.get("budget", {}).get("cap", 834)
                if args.continue_profile:
                    from v4.d5_menu import snapshot, validate
                    data = json.loads(path.read_bytes())["current_run_state"]
                    validate(snapshot(path, data["current_wave"]), character, difficulty=args.danger)
                    menu.saved = saved
                    menu.saved_wave = data["current_wave"] + 1
                    print("Waiting to continue", menu.saved_wave, flush=True)
                    while prior_state == "stop" and not (output/"continue.request").exists():
                        if (RUNS/"stop.request").exists():
                            outcome="stop"
                            return
                        time.sleep(.25)
                if marathon: menu.capture_process=capture[1]
                with live_game(match, menu) as game:
                    game.decision_pipeline.trajectory_guard = True
                    # Calibrated for the fresh path with movement-time polling.
                    game.use_processing_delay = fresh and os.getenv("BROTATO_POLL_AT_MOVEMENT", "1") == "1"
                    outcome = train(game, menu, learner, match, args.steps)
                if marathon:
                    capture[0].append(outcome)
                    if outcome=="death": queue.append(character)
            if fresh and args.danger == 5 and not args.steps:
                try:
                    from v4.shop_handoff import report_shop
                    report_shop(match, character, outcome)
                except Exception as exc:
                    # A local report must never interrupt checkpoint saving.
                    print("Shop report skipped", type(exc).__name__, flush=True)
            learner.start = True
            if learner.updates and index < args.games:
                learner.save("latest")
            if (
                outcome in ("interrupted", "stop", "budget")
                or (RUNS / "stop.request").exists()
            ):
                break
    finally:
        if continuous:
            learner.close()
            if carry:
                carry.close()
        # A very short run can end before a full rollout. Preserve genuine
        # save progress and the step counter, without claiming a weight update.
        if (learner.updates or (saved and outcome == "death" and learner.steps > 0)
                or (frozen and learner.inference_only > 0)):
            learner.save("final")
            restored = load_temporal_checkpoint(learner.latest, device="cpu")
            if (
                weights(restored) != learner.previous
                or (learner.initial != learner.previous) != bool(learner.updates)
            ):
                raise RuntimeError("Checkpoint verification failed")
            if carry:
                # The trained branch stays in arena_final.zip. Preserve the exact
                # loaded general-policy file for the next independent game.
                trial = dict(trial, final=learner.previous, reload=True, updates=learner.updates)
                if hasattr(learner, "boss_lab"):
                    trial["movement"] = learner.boss_lab.verify()
                    if trial["movement"]["decisions"] != learner.inference_only:
                        raise RuntimeError("Missing large-model decisions")
                shutil.copyfile(source, output / "policy_final.zip")
                carried = load_temporal_checkpoint(output / "policy_final.zip", device="cpu")
                if weights(carried) != carry.initial:
                    raise RuntimeError("General checkpoint carry-forward failed")
            atomic_json(
                output / "integrity.json",
                {
                    "steps": learner.steps,
                    "updates": learner.updates,
                    "initial": (carry or learner).initial,
                    "final": (carry or learner).previous,
                    **({"arena_trial": trial} if trial else {}),
                    "reload": True,
                    "trained_steps": learner.updates * ROLLOUT,
                    "inference_only": getattr(learner, "inference_only", 0),
                },
            )
            (RUNS / "verified.tmp").write_text(output.name)
            (RUNS / "verified.tmp").replace(RUNS / "verified")
            print("Verified reload:", learner.latest, flush=True)
        atomic_json(
            output / "session.json",
            {"state": outcome, "steps": learner.steps, "updates": learner.updates},
        )
        (RUNS / "overlay.txt").write_text(
            f"ARENA MODEL   |   {outcome.upper()}   |   INFERENCE ONLY" if frozen else
            f"AI TRAINING   |   {outcome.upper()}   |   {learner.updates} PPO UPDATES"
        )
    # Training labels belong to completed recordings. Keep both processing
    # time and any diagnostic failure outside the game and save path.
    if outcome in ("victory", "death"):
        for match in output.glob("match-*"):
            if (match / "combat-events.jsonl").is_file():
                try:
                    from tools.launch.combat_review import review
                    print("Combat review", review(match, save=True)["totals"], flush=True)
                except Exception as exc:
                    print("Combat review skipped", type(exc).__name__, str(exc), flush=True)


if __name__ == "__main__":
    main()
