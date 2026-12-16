"""Danger 5 training with separate horde and boss weights. Freeze ordinary waves."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from tempfile import mkdtemp

from common import d, root, run, Live, load_config, BrotatoApiEnv, load_temporal_checkpoint, torch
from economy import EconomyVectorizer
from encounters import targets, retry_action
from routing import branch, finished
from stable_baselines3.common.logger import configure
from v4.reward import ApiRewardEngine
import numpy as np

PREV = root / "reports/danger5-boss-focus-1216"
SOURCE = Path((PREV/"source.txt").read_text())
PRIOR = Path((PREV/"model_dir.txt").read_text())
ROLLOUT = 256
os.environ["BROTATO_V4_LATE_WAVE_FOCUS"] = "1"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weights(model):
    h = hashlib.sha256()
    for param in model.policy.state_dict().values():
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atomic_json(p, data):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(data, default=str))
    temp.replace(p)


class PracticeShop(Live):
    retries = 0
    _retry_id = None

    def reset_episode(self):
        super().reset_episode()
        self._retry_id = None

    def decide(self, s):
        # Confirm can disable before the old dialog leaves the screen.
        # Suppress the full-run Cancel fallback during that transition.
        if s.get("phase") == "game_over" and self._retry_id and any(
            a.get("id") == self._retry_id and not a.get("enabled")
            for a in s.get("ui", {}).get("actions", ())
        ):
            return None
        action = retry_action(s)
        if action is not None:
            self._retry_id = action["id"] if action["name"] == "ConfirmButton" else None
            self.retries += 1
            print("Retry wave", s["wave"]["number"], action["name"], self.retries, flush=True)
            return action
        return super().decide(s)


class Learner:
    """One model, optimizer and on-policy rollout per encounter type."""

    def __init__(self, name, path, output):
        self.name = name
        self.source = path
        self.output = output
        self.steps = self.updates = 0
        self.start = True
        self.latest = str(path)
        self.model = m = load_temporal_checkpoint(str(path), device="cpu",
                                                  n_steps=ROLLOUT, batch_size=64, n_epochs=4)
        assert m.n_envs == 1 and m.rollout_buffer.buffer_size == ROLLOUT
        assert m.get_env() is None  # We pause the shared simulator once per update.
        m.set_logger(configure(str(output/"logs"/name), ["csv"]))
        m.learning_rate = 2e-5
        m.lr_schedule = lambda _: 2e-5
        for group in m.policy.optimizer.param_groups:
            group["lr"] = 2e-5
        m.ent_coef = .001
        m.bc_coefficient = m.bc_final_coefficient = 0.
        m.bc_batches = 0
        self.initial = self.previous = weights(m)

    def predict(self, obs):
        policy = self.model.policy
        policy.set_training_mode(False)
        with torch.no_grad():
            action, value, logp = policy(policy.obs_to_tensor(obs)[0])
        return int(action.item()), value, logp

    def observe(self, obs, decision, reward, next_obs, end, game):
        m = self.model
        buffer = m.rollout_buffer
        action, value, logp = decision
        buffer.add(obs, np.array([[action]]), np.array([reward]),
                   np.array([self.start]), value, logp)
        self.start = end
        self.steps += 1
        m.num_timesteps += 1
        if not buffer.full:
            return
        game.set_training_paused(True)
        try:
            with torch.no_grad():
                last = m.policy.predict_values(m.policy.obs_to_tensor(next_obs)[0])
            buffer.compute_returns_and_advantage(last_values=last, dones=np.array([end]))
            m.train()
            m.logger.dump(self.steps)
            current = weights(m)
            if current == self.previous:
                raise RuntimeError(f"{self.name} update produced no change")
            self.previous = current
            self.updates += 1
            buffer.reset()
            if self.updates == 1 or self.updates % 5 == 0:
                self.save(f"{self.steps:06d}")
            print("Update", self.name, self.updates, self.steps, current[:12], flush=True)
        finally:
            game.set_training_paused(False)

    def save(self, tag):
        path = self.output/f"{self.name}_{tag}.zip"
        tmp = self.output/f"{self.name}_pending.zip"
        self.model.save(str(tmp))
        tmp.replace(path)
        self.latest = str(path)


def preflight(frozen, models):
    """Exercise two full PPO updates in disposable copies, without a game connection."""
    class Stub:
        paused = False

        def set_training_paused(self, value):
            assert value != self.paused
            self.paused = value

    game = Stub()
    original = weights(frozen)
    x = np.zeros(frozen.observation_space.shape, dtype=np.float32)
    frozen.predict(x)
    for name, model in models.items():
        other = models["boss" if name == "horde" else "horde"]
        unchanged = weights(other.model)
        for i in range(ROLLOUT):
            model.observe(x, model.predict(x), 0.01 + (i % 5) / 100,
                          x, (i + 1) % 64 == 0, game)
        assert model.updates == 1 and not game.paused
        assert weights(frozen) == original and weights(other.model) == unchanged
        assert weights(load_temporal_checkpoint(model.latest, device="cpu")) == model.previous
    print("ISOLATION PASS: frozen, boss, horde, checkpoint reload", flush=True)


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
        s = dict(running=running, seconds=round(elapsed,2),
                 remaining_seconds=max(0,round(self.budget-elapsed)),
                 clock=time.strftime("%H:%M:%S"), frozen_steps=self.frozen_steps,
                 steps=sum(m.steps for m in self.models.values()),
                 updates=sum(m.updates for m in self.models.values()),
                 retries=self.game.ui_controller.retries, attempts=self.attempts,
                 finished=len(self.ended), totals=dict(self.totals),
                 names=dict(self.names), mean_reward=mean(self.ended), **self.live)
        for key, model in self.models.items():
            s[key+"_steps"] = model.steps
            s[key+"_updates"] = model.updates
            s[key+"_checkpoint"] = model.latest
            s[key+"_reward"] = mean(self.records[key])
            s[key+"_finished"] = len(self.records[key])
        if mode:
            s["mode"] = mode
        atomic_json(self.output/"status.json", s)

    def begin(self, state, kind):
        self.attempts += 1
        wave = state["wave"]["number"]
        names = targets(state) if kind == "boss" else ["horde"]
        self.names.update(set(names))
        self.episode = dict(attempt=self.attempts, wave=wave, names=names, kind=kind,
                            start_hp=state["player"]["health"], reward=0., steps=0,
                            idle=0, damage=0., warnings=0, corrections=0)
        print("Encounter", self.attempts, wave, names, flush=True)
        path = self.output/f"pre-wave-{wave}.json"
        if not path.exists():
            try:
                raw = run.read_bytes()
                snap = json.loads(raw.decode("utf8"))["current_run_state"]
                if snap and snap.get("current_wave")==wave-1 and snap.get("current_difficulty")==5:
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
            ep["damage"] += max(0, before["player"]["health"]-after["player"]["health"])
        if end:
            outcome = ("victory" if after.get("victory") else "death" if after.get("dead")
                       else "wave_clear" if after["wave"]["number"]>wave else "target_gone")
            self.totals[outcome] += 1
            self.ended.append(ep["reward"])
            self.records[ep["kind"]].append(ep["reward"])
            row = dict(ep, outcome=outcome, clock=time.strftime("%H:%M:%S"),
                       total_steps=sum(m.steps for m in self.models.values()))
            with (d/"fights.jsonl").open("a", encoding="utf8") as log:
                print(json.dumps(row), file=log)
            print("Fight result", row, flush=True)
            self.episode = None

    def run(self):
        obs = None
        self.write(mode="connecting")
        while time.monotonic() - self.start < self.budget:
            if any((p/"stop.request").exists() for p in (d, self.output)):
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
            if end or starting or time.monotonic()-self.last_write >= 1:
                player = before["player"]
                self.live = dict(mode="training" if learner else "frozen", kind=kind,
                    wave=before["wave"]["number"], bosses=targets(before),
                    hp=player["health"], max_hp=player["max_health"],
                    materials=before["counters"]["materials"],
                    seconds_left=round(before["wave"]["time_left"],1),
                    current_reward=round(self.episode["reward"],2) if self.episode else None)
                self.write()
            obs = None if done or trunc else nxt


def start():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checking = "--check" in sys.argv
    cfg = load_config()
    assert cfg.safety_shield and cfg.automate_menus
    assert digest(SOURCE) == (PREV/"source.sha256").read_text()
    frozen = load_temporal_checkpoint(str(SOURCE), device="cpu")
    original = weights(frozen)
    assert tuple(frozen.observation_space.shape) == (EconomyVectorizer().observation_size,)
    boss_source = PRIOR/"boss_final.zip"
    if checking:
        output = Path(mkdtemp(prefix="offline-check-", dir=d))
        if not boss_source.exists():
            boss_source = sorted(PRIOR.glob("boss_[0-9]*.zip"))[-1]
    else:
        assert not (d/"model_dir.txt").exists() and not (d/"stop.request").exists()
        prior = json.loads((PRIOR/"status.json").read_text())
        assert not prior["running"]
        integrity = json.loads((PRIOR/"integrity.json").read_text())
        assert integrity["original_unchanged"]
        budget = int(prior["remaining_seconds"])
        assert budget > 0
        output = Path(mkdtemp(prefix=datetime.now().strftime("online-learning-%Y%m%d-%H%M%S-horde-boss-"),
                              dir=SOURCE.parent.parent))
    models = {"horde": Learner("horde", SOURCE, output),
              "boss": Learner("boss", boss_source, output)}
    assert original == models["horde"].initial
    if checking:
        preflight(frozen, models)
        return
    assert models["boss"].initial == integrity["trained_policy_sha256"]
    for name, model in models.items():
        shutil.copy2(model.source, output/f"{name}_baseline.zip")
        assert digest(output/f"{name}_baseline.zip") == digest(model.source)
    atomic_json(output/"settings.json", dict(source=str(SOURCE), boss_source=str(boss_source),
        original=digest(SOURCE), boss_sha256=digest(boss_source), seconds=budget,
        rollout=ROLLOUT, minibatch=64, lr=2e-5, epochs=4, regular="frozen",
        training="live elite or boss, separately scheduled hordes", prior_updates=prior["updates"]))
    game = BrotatoApiEnv(cfg, vectorizer=EconomyVectorizer(), state_hz=24)
    game.ui_controller = PracticeShop(build_profile="ranged_sustain", decision_log_path=d/"shop.jsonl")
    game.reward_engine = ApiRewardEngine(late_wave_focus=True)
    session = Practice(game, models, frozen, output, budget)
    (d/"model_dir.txt").write_text(str(output))
    complete = False
    print("Live practice", budget, output, {k:v.initial[:12] for k,v in models.items()}, flush=True)
    try:
        session.run()
        complete = True
    finally:
        try:
            game.set_training_paused(False)
            game.close()
        finally:
            for model in models.values():
                model.save("final" if complete else "interrupted")
            session.write(False, "finished" if complete else "interrupted")
            intact = weights(frozen) == original and all(
                digest(m.source) == digest(output/f"{k}_baseline.zip") for k,m in models.items())
            atomic_json(output/"integrity.json", dict(original_unchanged=intact,
                policy_hashes={k: weights(m.model) for k,m in models.items()}))
            assert intact


if __name__ == "__main__":
    start()
