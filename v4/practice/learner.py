"""On-policy learning for a single specialist and offline isolation checks."""

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from brotato_ai.training.checkpoints import load_temporal_checkpoint

from .runtime import weights

ROLLOUT = 256


class Learner:
    """One model, optimizer and on-policy rollout per encounter type."""

    def __init__(self, name, path, output):
        self.name = name
        self.source = path
        self.output = output
        self.steps = self.updates = 0
        self.start = True
        self.latest = str(path)
        self.model = m = load_temporal_checkpoint(
            str(path), device="cpu", n_steps=ROLLOUT, batch_size=64, n_epochs=4
        )
        assert m.n_envs == 1 and m.rollout_buffer.buffer_size == ROLLOUT
        assert m.get_env() is None
        m.set_logger(configure(str(output / "logs" / name), ["csv"]))
        m.learning_rate = 2e-5
        m.lr_schedule = lambda _: 2e-5
        for group in m.policy.optimizer.param_groups:
            group["lr"] = 2e-5
        m.ent_coef = 0.001
        m.bc_coefficient = m.bc_final_coefficient = 0.0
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
        buffer.add(
            obs, np.array([[action]]), np.array([reward]), np.array([self.start]), value, logp
        )
        self.start = end
        self.steps += 1
        m.num_timesteps += 1
        if buffer.full:
            self.commit_rollout(next_obs, end, game)

    def commit_rollout(self, next_obs, end, game):
        """The regular practice runner waits for the new policy."""
        game.set_training_paused(True)
        try:
            self.train_rollout(next_obs, end)
        finally:
            game.set_training_paused(False)

    def train_rollout(self, next_obs, end):
        """Consume one complete rollout with exclusive access to the training model."""
        m = self.model
        buffer = m.rollout_buffer
        with torch.no_grad():
            last = m.policy.predict_values(m.policy.obs_to_tensor(next_obs)[0])
        buffer.compute_returns_and_advantage(last_values=last, dones=np.array([end]))
        m.train()
        m.logger.dump(self.steps)
        current = weights(m)
        if current == self.previous:
            raise RuntimeError(f"{self.name} update produced no change")
        self.previous = current
        buffer.reset()
        if self.updates == 0 or (self.updates + 1) % 5 == 0:
            self.save(f"{self.steps:06d}")
        self.updates += 1
        print("Update", self.name, self.updates, self.steps, current[:12], flush=True)

    def save(self, tag):
        path = self.output / f"{self.name}_{tag}.zip"
        tmp = self.output / f"{self.name}_pending.zip"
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
            model.observe(x, model.predict(x), 0.01 + (i % 5) / 100, x, (i + 1) % 64 == 0, game)
        assert model.updates == 1 and not game.paused
        assert weights(frozen) == original and weights(other.model) == unchanged
        assert weights(load_temporal_checkpoint(model.latest, device="cpu")) == model.previous
    print("ISOLATION PASS: frozen, boss, horde, checkpoint reload", flush=True)
