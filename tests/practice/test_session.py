"""Run the control loops against a scripted bridge without opening a socket."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from v4.practice.evaluate import SingleRun, evaluate
from v4.practice.shop import PracticeShop
from v4.practice.train import Practice


def frame(n, *, horde=False, boss=False, dead=False):
    return dict(
        phase="game_over" if dead else "combat",
        dead=dead,
        victory=False,
        wave=dict(number=n, is_horde=horde, time_left=20, duration=20),
        player=dict(health=0 if dead else 15, max_health=15),
        counters=dict(kills=0, materials=30),
        enemies=[dict(id="mantis", is_elite=True)] if boss else [],
    )


class Script:
    def __init__(self, shop, states):
        self.ui_controller = shop
        self.frames = iter(states)
        self.server = SimpleNamespace(last_hello={})
        self.actions = []
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.last_state = next(self.frames)
        return 0, {}

    def step(self, action):
        self.actions.append(action)
        self.last_state = next(self.frames)
        return 0, 1, self.last_state["dead"], False, {"applied_action": action}


class Policy:
    def __init__(self, number):
        self.number = number

    def predict(self, obs, deterministic=False):
        return np.int64(self.number), None


@pytest.mark.parametrize("lose", [True, False])
def test_one_attempt_does_not_reset_after_death(tmp_path, lose):
    shop = SingleRun(tmp_path / "missing.json")
    shop.starts = 1
    states = [frame(n, horde=n == 11, boss=n in (14, 17, 20)) for n in range(1, 21)]
    states = states[:9] + [frame(9, dead=True)] if lose else states + [frame(21)]
    env = Script(shop, states)
    evaluate(env, dict(frozen=Policy(1), boss=Policy(2), horde=Policy(3)), tmp_path)
    result = json.loads((tmp_path / "finish.json").read_text())
    assert result["outcome"] == ("death" if lose else "wave_20_clear")
    assert env.resets == 1 and result["retries"] == 0
    assert env.actions == ([1] * 9 if lose else [1] * 10 + [3, 1, 1, 2, 1, 1, 2, 1, 1, 2])


def test_reject_mid_wave_start(tmp_path):
    shop = SingleRun()
    shop.starts = 1
    state = frame(1)
    state["wave"]["time_left"] = 3
    env = Script(shop, [state])
    with pytest.raises(RuntimeError, match="fresh"):
        evaluate(env, {}, tmp_path)
    assert not env.actions


def test_practice_only_updates_correct_learner(tmp_path):
    class Learner:
        def __init__(self, number):
            self.number = number
            self.start = True
            self.steps = self.updates = 0
            self.latest = "test"
            self.ends = []

        def predict(self, obs):
            return (self.number,)

        def observe(self, obs, decision, reward, nxt, end, game):
            self.steps += 1
            self.ends.append(end)
            self.start = end
            if self.number == 2:
                (tmp_path / "stop.request").touch()

    states = [
        frame(10),
        frame(11, horde=True),
        frame(11, horde=True),
        frame(12),
        frame(14, boss=True),
        frame(14, dead=True),
    ]
    env = Script(PracticeShop(tmp_path / "missing.json"), states)
    models = dict(horde=Learner(3), boss=Learner(2))
    run = Practice(env, models, Policy(1), tmp_path, 60)
    run.run()
    assert env.actions == [1, 3, 3, 1, 2]
    assert models["horde"].ends == [False, True]
    assert models["boss"].ends == [True]
    assert run.frozen_steps == 2
    assert [
        json.loads(r)["outcome"] for r in (tmp_path / "fights.jsonl").read_text().splitlines()
    ] == ["wave_clear", "death"]
