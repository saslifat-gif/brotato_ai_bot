"""Gymnasium adapter for the GitHub V4 full-arena observation and nine inputs."""
import gymnasium as gym
import numpy as np
from v4.combat_base import FullArenaCombatVectorizer
from .world import World, HORIZON


class CommonArena(gym.Env):
    def __init__(self, states, horizon=HORIZON):
        if not states:
            raise ValueError("Supply combat snapshots")
        self.states = states
        self.horizon = horizon
        self.encoder = FullArenaCombatVectorizer()
        self.observation_space = gym.spaces.Box(-1., 1., (self.encoder.observation_size,), np.float32)
        self.action_space = gym.spaces.Discrete(9)
        self.world = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = (options or {}).get("index")
        if index is None:
            index = self.np_random.integers(len(self.states))
        self.world = World(self.states[index],horizon=self.horizon)
        return self.encoder.build(self.world.state), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Expected a movement index from 0 through 8")
        # Approximate the observed single- and double-tick mix near damage.
        interval = (1 if self.np_random.random() < .5 else 2) / 24
        start = self.world.elapsed
        info = self.world.advance(int(action), interval)
        duration = self.world.elapsed - start
        terminated = info["contact"] is not None
        truncated = self.world.done and not terminated
        self.world.done |= terminated
        # Exposure ends this drill. A material touch can only break a safe tie.
        reward = -1. if terminated else .24*duration + .001 * int(info["gap"] >= 15 and info["materials_touched"] > 0)
        return self.encoder.build(self.world.observation(), int(action)), reward, terminated, truncated, info
