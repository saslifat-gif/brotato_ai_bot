"""Train independent specialists and keep ordinary combat frozen."""

import json
import shutil
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from brotato_ai.training.checkpoints import load_temporal_checkpoint

from .economy import EconomyVectorizer
from .learner import ROLLOUT, Learner, preflight
from .routing import branch, finished, targets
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
from .shop import PracticeShop


class Practice:
    def __init__(self, game, models, frozen, output, budget):
        self.game, self.models, self.frozen = game, models, frozen
        self.output, self.budget = output, budget
        self.start = time.monotonic()
        self.last_write = 0
        self.attempts = self.frozen_steps = 0
        self.ended = []
        self.records = {"boss": [], "horde": []}
        self.totals, self.names = Counter(), Counter()
        self.live = {}
        self.episode = None

    def write(self, running=True, mode=None):
        now = time.monotonic()
        self.last_write = now
        elapsed = now - self.start

        def mean(values):
            return round(sum(values[-20:]) / len(values[-20:]), 2) if values else None

        s = dict(
            running=running,
            seconds=round(elapsed, 2),
            remaining_seconds=max(0, round(self.budget - elapsed)),
            clock=time.strftime("%H:%M:%S"),
            frozen_steps=self.frozen_steps,
            steps=sum(m.steps for m in self.models.values()),
            updates=sum(m.updates for m in self.models.values()),
            retries=self.game.ui_controller.retries,
            attempts=self.attempts,
            finished=len(self.ended),
            totals=dict(self.totals),
            names=dict(self.names),
            mean_reward=mean(self.ended),
            **self.live,
        )
        for key, model in self.models.items():
            s[key + "_steps"] = model.steps
            s[key + "_updates"] = model.updates
            s[key + "_checkpoint"] = model.latest
            s[key + "_reward"] = mean(self.records[key])
            s[key + "_finished"] = len(self.records[key])
        if mode:
            s["mode"] = mode
        atomic_json(self.output / "status.json", s)

    def begin(self, state, kind):
        self.attempts += 1
        wave = state["wave"]["number"]
        names = targets(state) if kind == "boss" else ["horde"]
        self.names.update(set(names))
        self.episode = dict(
            attempt=self.attempts,
            wave=wave,
            names=names,
            kind=kind,
            start_hp=state["player"]["health"],
            reward=0.0,
            steps=0,
            idle=0,
            damage=0.0,
            warnings=0,
            corrections=0,
        )
        print("Encounter", self.attempts, wave, names, flush=True)
        path = self.output / f"pre-wave-{wave}.json"
        if not path.exists():
            try:
                raw = self.game.ui_controller.save_path.read_bytes()
                snap = json.loads(raw.decode("utf8"))["current_run_state"]
                if (
                    snap
                    and snap.get("current_wave") == wave - 1
                    and snap.get("current_difficulty") == 5
                ):
                    path.write_bytes(raw)
            except (OSError, ValueError, KeyError, TypeError):
                pass

    def record(self, before, after, info, reward, end):
        ep = self.episode
        wave = ep["wave"]
        ep["steps"] += 1
        ep["reward"] += float(reward)
        ep["idle"] += int(info["applied_action"] == 0)
        ep["warnings"] += int(bool(before.get("attack_indicators")))
        ep["corrections"] += int(info.get("hazard_source") == "elite_escape")
        if after.get("dead") or after["wave"]["number"] == wave:
            ep["damage"] += max(0, before["player"]["health"] - after["player"]["health"])
        if end:
            if after.get("victory"):
                outcome = "victory"
            elif after.get("dead"):
                outcome = "death"
            elif after["wave"]["number"] > wave:
                outcome = "wave_clear"
            else:
                outcome = "target_gone"
            self.totals[outcome] += 1
            self.ended.append(ep["reward"])
            self.records[ep["kind"]].append(ep["reward"])
            row = dict(
                ep,
                outcome=outcome,
                clock=time.strftime("%H:%M:%S"),
                total_steps=sum(m.steps for m in self.models.values()),
            )
            append_json(self.output / "fights.jsonl", row)
            print("Fight result", row, flush=True)
            self.episode = None

    def run(self):
        obs = None
        self.write(mode="connecting")
        while time.monotonic() - self.start < self.budget:
            if (self.output / "stop.request").exists():
                break
            if obs is None:
                obs, _ = self.game.reset()
            before = self.game.last_state
            kind = branch(before)
            learner = self.models.get(kind)
            starting = learner and learner.start
            if learner:
                if starting:
                    self.begin(before, kind)
                decision = learner.predict(obs)
                action = decision[0]
            else:
                assert self.episode is None
                action = int(self.frozen.predict(obs, deterministic=False)[0])
            nxt, reward, done, trunc, info = self.game.step(action)
            after = self.game.last_state
            end = finished(before, after, done, trunc)
            if learner:
                learner.observe(obs, decision, reward, nxt, end, self.game)
                self.record(before, after, info, reward, end)
            else:
                self.frozen_steps += 1
            if end or starting or time.monotonic() - self.last_write >= 1:
                player = before["player"]
                self.live = dict(
                    mode="training" if learner else "frozen",
                    kind=kind,
                    wave=before["wave"]["number"],
                    bosses=targets(before),
                    hp=player["health"],
                    max_hp=player["max_health"],
                    materials=before["counters"]["materials"],
                    seconds_left=round(before["wave"]["time_left"], 1),
                    current_reward=round(self.episode["reward"], 2) if self.episode else None,
                )
                self.write()
            obs = None if done or trunc else nxt


def run_session(output, baseline, boss, seconds, save, check):
    frozen = load_temporal_checkpoint(str(baseline), device="cpu")
    original = weights(frozen)
    if tuple(frozen.observation_space.shape) != (EconomyVectorizer().observation_size,):
        raise ValueError("Incompatible baseline observation size")
    models = {"horde": Learner("horde", baseline, output), "boss": Learner("boss", boss, output)}
    if original != models["horde"].initial:
        raise ValueError("Horde baseline does not match the frozen model")
    if check:
        preflight(frozen, models)
        return
    for name, model in models.items():
        shutil.copy2(model.source, output / f"{name}_baseline.zip")
        if digest(output / f"{name}_baseline.zip") != digest(model.source):
            raise OSError(f"Invalid {name} checkpoint copy")
    atomic_json(
        output / "settings.json",
        dict(
            source=str(baseline),
            boss_source=str(boss),
            original=digest(baseline),
            boss_sha256=digest(boss),
            seconds=seconds,
            rollout=ROLLOUT,
            minibatch=64,
            lr=2e-5,
            epochs=4,
            regular="frozen",
            training="live elite or boss, separately scheduled hordes",
        ),
    )
    shop = PracticeShop(save, output / "shop.jsonl")
    complete = False
    with live_game(output, shop) as game:
        session = Practice(game, models, frozen, output, seconds)
        try:
            session.run()
            complete = True
        finally:
            for model in models.values():
                model.save("final" if complete else "interrupted")
            intact = weights(frozen) == original and all(
                digest(m.source) == digest(output / f"{k}_baseline.zip") for k, m in models.items()
            )
            atomic_json(
                output / "integrity.json",
                dict(
                    original_unchanged=intact,
                    policy_hashes={k: weights(m.model) for k, m in models.items()},
                ),
            )
            session.write(False, "finished" if complete else "interrupted")
            if not intact:
                raise RuntimeError("A source policy changed during training")


def main():
    cli = parser("practice", __doc__)
    cli.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Frozen temporal policy and initial horde weights",
    )
    cli.add_argument("--boss", type=Path, help="Initial boss checkpoint (defaults to baseline)")
    cli.add_argument("--seconds", type=int, default=3600)
    args = cli.parse_args()
    if args.seconds <= 0:
        cli.error("--seconds must be positive")
    baseline = args.baseline.resolve(strict=True)
    boss = (args.boss or baseline).resolve(strict=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.check:
        with TemporaryDirectory() as tmp:
            run_session(Path(tmp), baseline, boss, args.seconds, None, True)
    else:
        save = find_save(args.save)
        output = prepare_output(args.output, "practice")
        print("Training directory", output, flush=True)
        run_session(output, baseline, boss, args.seconds, save, False)


if __name__ == "__main__":
    main()
