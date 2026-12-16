"""Evaluate one fresh Danger 5 run with frozen policies and no wave retries."""

import json
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from brotato_ai.training.checkpoints import load_temporal_checkpoint

from .economy import EconomyVectorizer
from .routing import branch, targets
from .runtime import (
    append_json,
    atomic_json,
    digest,
    find_save,
    live_game,
    parser,
    prepare_output,
    weights,
)
from .shop import TRACKED, SmgShop, stat_key


def classify(number, after):
    """A shop after wave 20 counts as a clear in Endless mode."""
    if after.get("victory"):
        return "victory" if number == 20 else "interrupted"
    if after.get("dead") or after.get("phase") == "game_over":
        return "death"
    advanced = wave(after) == number + 1
    if number == 20 and (advanced or (wave(after) == 20 and after.get("phase") == "shop")):
        return "wave_20_clear"
    return "clear" if advanced else "interrupted"


def wave(s):
    return int(s["wave"]["number"])


def read_build(n, save, output):
    try:
        raw = save.read_bytes()
        saved = json.loads(raw.decode("utf8"))["current_run_state"]
        if saved.get("current_wave") != n or not saved.get("players_data"):
            return None
        pl = saved["players_data"][0]
        data = dict(
            difficulty=saved["current_difficulty"],
            character=pl["current_character"],
            endless=saved.get("is_endless_run"),
            schedule=saved.get("elites_spawn", [])[:5],
            weapons=[v["my_id"] for v in pl["weapons"]],
            items=[v["my_id"] for v in pl["items"]],
            gold=pl["gold"],
            stats={k: pl["effects"].get(stat_key(k)) for k in TRACKED},
        )
        (output / f"shop-{n:02d}.json").write_bytes(raw)
        return data
    except (KeyError, ValueError, TypeError, IndexError, OSError):
        return None


class ReachedShop(Exception):
    pass


class SingleRun(SmgShop):
    active = False
    starts = 0
    final_shop = None

    def decide(self, s):
        if self.active:
            if s.get("phase") in ("game_over", "victory", "menu"):
                return None
            if wave(s) == 20 and s.get("phase") == "shop" and not s.get("dead"):
                self.final_shop = s
                raise ReachedShop
        a = super().decide(s)
        if a and a["role"] in ("restart", "start", "resume"):
            if (
                self.active
                or a["name"] not in ("CancelButton", "RestartButton")
                or a["id"].startswith("bridge:")
            ):
                raise RuntimeError(f"Unexpected restart action {a['name']}")
            if a["name"] == "RestartButton":
                self.starts += 1
                if self.starts != 1:
                    raise RuntimeError("Multiple full game restarts")
        return a


def load_policies(models):
    paths = {
        "frozen": models / "horde_baseline.zip",
        "boss": models / "boss_final.zip",
        "horde": models / "horde_final.zip",
    }
    source = json.loads((models / "settings.json").read_text())
    integrity = json.loads((models / "integrity.json").read_text())
    if not integrity["original_unchanged"] or digest(paths["frozen"]) != source["original"]:
        raise ValueError("Frozen baseline failed integrity verification")
    objects = {}
    for name, path in paths.items():
        model = load_temporal_checkpoint(str(path), device="cpu")
        if model.observation_space.shape != (EconomyVectorizer().observation_size,):
            raise ValueError(f"Incompatible {name} observation size")
        if name != "frozen" and weights(model) != integrity["policy_hashes"][name]:
            raise ValueError(f"Unexpected {name} weights")
        model.policy.set_training_mode(False)
        model.predict(np.zeros(model.observation_space.shape, np.float32), deterministic=False)
        objects[name] = model
    metadata = {
        k: dict(path=str(p), sha256=digest(p), weights=weights(objects[k]))
        for k, p in paths.items()
    }
    return objects, metadata


def action(policy, obs):
    return int(policy.predict(obs, deterministic=False)[0].item())


def start_attempt(env, policy):
    shop = env.ui_controller
    print("Waiting for native restart", flush=True)
    obs, meta = env.reset()
    # Only the native full Restart button can start the scored game.
    while wave(env.last_state) != 1 and not shop.starts:
        s = env.last_state
        obs, _, done, trunc, _ = env.step(action(policy[branch(s)], obs))
        if done or trunc:
            obs, meta = env.reset()
    state = env.last_state
    if (
        wave(state) != 1
        or shop.starts != 1
        or state["phase"] != "combat"
        or state["wave"]["time_left"] < state["wave"]["duration"] - 3
    ):
        raise RuntimeError("A fresh native wave 1 start was not observed")
    shop.active = True
    return obs, meta


def begin_wave(s):
    hp = s["player"]["health"]
    return dict(
        wave=wave(s),
        steps=0,
        kind="ordinary",
        names=[],
        kills=0,
        damage=0,
        low_hp=hp,
        start_hp=hp,
        end_hp=hp,
        max_hp=s["player"]["max_health"],
        start_cash=s["counters"]["materials"],
        cash=s["counters"]["materials"],
        warnings=0,
        overrides=0,
        idle=0,
        reward=0,
        steps_by={},
    )


def observe(cur, s, kind):
    hp = s["player"]["health"]
    names = targets(s)
    if kind != "frozen":
        cur["kind"] = kind
    if names:
        cur["names"] = sorted(set(cur["names"] + names))
    cur["kills"] = max(cur["kills"], s["counters"]["kills"])
    cur["cash"] = s["counters"]["materials"]
    cur["damage"] += max(0, cur["end_hp"] - hp)
    cur["low_hp"] = min(cur["low_hp"], hp)
    cur["end_hp"] = hp
    cur["max_hp"] = s["player"]["max_health"]
    cur["warnings"] += int(bool(s.get("attack_indicators")))
    cur["steps"] += 1
    cur["steps_by"][kind] = cur["steps_by"].get(kind, 0) + 1


def evaluate(env, policy, output):
    shop = env.ui_controller
    by = Counter()
    results = []
    build = {}
    obs, meta = start_attempt(env, policy)
    state = env.last_state
    start = time.time()
    cur = {}

    def write(stage, state, kind="", outcome=None):
        player = state.get("player", {})
        data = dict(
            stage=stage,
            outcome=outcome,
            clock=time.strftime("%H:%M:%S"),
            elapsed=round(time.time() - start),
            wave=wave(state),
            time_left=round(state["wave"].get("time_left", 0), 2),
            kind=kind,
            hp=player.get("health"),
            max_hp=player.get("max_health"),
            materials=state["counters"]["materials"],
            current=cur,
            results=results,
            steps=dict(by),
            retries=0,
            build=build,
            targets=targets(state),
        )
        atomic_json(output / "status.json", data)

    atomic_json(
        output / "started.json",
        dict(
            clock=time.strftime("%H:%M:%S"),
            wave=state["wave"],
            hp=state["player"]["health"],
            materials=state["counters"]["materials"],
            combat=state.get("combat"),
            native_restarts=shop.starts,
            sent=meta.get("ui_sent"),
            bridge=(env.server.last_hello or {}).get("mod_version"),
        ),
    )
    print("Fresh attempt", state["wave"], shop.starts, flush=True)
    last = 0
    while True:
        s = env.last_state
        n = wave(s)
        kind = branch(s)
        hp = s["player"]["health"]
        if not cur:
            cur = begin_wave(s)
            print("Wave", n, "start", hp, "cash", cur["start_cash"], flush=True)
        observe(cur, s, kind)
        by[kind] += 1
        if time.time() - last >= 1:
            write("playing", s, kind)
            last = time.time()
        shop_clear = False
        try:
            obs, reward, done, trunc, info = env.step(action(policy[kind], obs))
            after = env.last_state
            cur["overrides"] += int(bool(info.get("safety_overridden")))
            cur["idle"] += int(info.get("applied_action") == 0)
            cur["reward"] += float(reward)
        except ReachedShop:
            after = shop.final_shop
            shop_clear = True
            done = trunc = False
        if not (shop_clear or done or trunc or wave(after) != n):
            continue
        victory = bool(after.get("victory"))
        final = classify(n, after)
        dead = final == "death"
        if dead:
            cur["damage"] += max(0, hp - after["player"]["health"])
            cur["end_hp"] = 0
            cur["low_hp"] = 0
            cur["seconds_left"] = s["wave"].get("time_left")
        win = final in ("victory", "wave_20_clear")
        outcome = "clear" if win else final
        cur["outcome"] = outcome
        cur["reward"] = round(cur["reward"], 2)
        cur["clock"] = time.strftime("%H:%M:%S")
        results.append(cur.copy())
        append_json(output / "waves.jsonl", cur)
        print("Wave result", cur, flush=True)
        if outcome == "clear":
            new_build = read_build(n, shop.save_path, output)
            if new_build:
                build = new_build
                if build["difficulty"] != 5 or build["character"] != "character_well_rounded":
                    raise ValueError("Expected Well-Rounded on Danger 5")
                append_json(output / "builds.jsonl", dict(wave=n, **build))
        if final != "clear":
            write("finished", after if dead else s, kind, final)
            atomic_json(
                output / "finish.json",
                dict(
                    outcome=final,
                    wave=n,
                    actual_phase=after["phase"],
                    actual_wave=wave(after),
                    victory=victory,
                    dead=dead,
                    shop_after_20=shop_clear,
                    retries=0,
                    native_restarts_before_start=shop.starts,
                    scored_steps=dict(by),
                    clock=time.strftime("%H:%M:%S"),
                ),
            )
            break
        cur = {}
        last = 0


def main():
    cli = parser("attempt", __doc__)
    cli.add_argument("--models", type=Path, required=True, help="Completed practice directory")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policy, metadata = load_policies(args.models.resolve(strict=True))
    if args.check:
        print("Verified frozen, boss and horde weights")
        return
    save = find_save(args.save)
    output = prepare_output(args.output, "attempt")
    print("Evaluation directory", output, flush=True)
    atomic_json(output / "weights.json", metadata)
    shop = SingleRun(save, output / "shop.jsonl")
    try:
        with live_game(output, shop) as env:
            evaluate(env, policy, output)
    except Exception as exc:
        atomic_json(
            output / "error.json",
            dict(
                clock=time.strftime("%H:%M:%S"),
                error=str(exc),
                trace=traceback.format_exc()[-1500:],
            ),
        )
        raise


if __name__ == "__main__":
    main()
