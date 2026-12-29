import numpy as np
import pytest

from brotato_ai.bridge.client import BridgeClient
from brotato_ai.bridge.protocol import BridgeProtocolError, action_message
from brotato_ai.control.attack_movement import timed_volley
from brotato_ai.control.stop_window import sweep_exits, tap_clearances
from brotato_ai.control.trajectory import input_lead
from brotato_ai.domain.decisions import HazardRisk
from tools.launch.escape_review import single_crossings


@pytest.mark.parametrize("model", ["disk", "linear", "pursuit"])
def test_step_gaps_preserve_minimum_on_the_correct_horizon(model):
    args = ((50., 600.), (2048., 1536.), 470., 3, 2,
            [[70., 500.], [350., 640.]], [[0., 210.], [-290., 0.]], [42., 38.], [False, True])
    options = dict(model=model, delays=(0, 2, 3), holds=(0, 2), follow=18)
    gap = sweep_exits(*args, per_step=True, **options)
    assert gap.shape == (3, 2, 8, 23, 2)
    assert np.isinf(gap[0, 0, :, 18:]).all()
    assert np.isfinite(gap[-1, -1]).all()
    np.testing.assert_allclose(gap.min(axis=(-2, -1)), sweep_exits(*args, **options))


def test_single_crossing_requires_one_affordable_body_and_confirmed_release():
    gap = np.ones((2, 1, 8, 21, 3))
    gap[:, 0, :, 3:8, 0] = 0
    gap[0, 0, 1, 3, 1] = -2  # another body on just one path
    gap[:, 0, 2, 10, 0] = -1  # a second overlap
    gap[:, 0, 3, 1:11, 0] = -1  # exceeds the duration bound
    gap[0, 0, 4, 3:8, 0] = 1
    gap[0, 0, 4, 12, 0] = 0  # too little time to verify an exit
    gap[1, 0, 5, 3:8] = [1, 0, 1]  # a different body for one delay
    gap[:, 0, 6, 3:8] = [1, 1, 0]  # projectile
    mobile = np.arange(8) != 7
    assert single_crossings(gap, (0, 3), mobile, [True, True, False], follow=18) == {1: 0}
    assert not single_crossings(gap, (0, 3), mobile, [False]*3, follow=18)
    with pytest.raises(ValueError):
        single_crossings(gap, (0, 3), mobile, [True]*3, follow=6)


def test_disk_bound_agrees_with_full_path_for_every_open_exit():
    rng = np.random.default_rng(19)
    for x, y in ((950, 610), (1840, 1510), (41, 1100)):
        theta = rng.uniform(0., 2*np.pi, 8)
        centers = np.column_stack([np.sin(theta), np.cos(theta)])*194 + [x, y]
        v = rng.normal(size=(8, 2))*161
        radii = rng.uniform(35, 70, 8)
        args = ((x, y), (2048., 1536.), 558., 4)
        rates = np.linalg.norm(v, axis=1)
        result = tap_clearances(*args, centers, rates, radii)
        test = sweep_exits(*args, 0, centers, v, radii, [True]*8,
                           holds=(2,), delays=(0, 1, 2, 3), model="disk").min(axis=(0, 1))
        mask = np.isfinite(result)
        np.testing.assert_allclose(result[mask], test[mask], atol=1e-7)
        for model in ("linear", "pursuit"):
            other = sweep_exits(*args, 0, centers, v, radii, [True]*8,
                                holds=(2,), delays=(0, 1, 2, 3), model=model)
            assert (other >= result-1e-8).all()


def test_escape_into_a_wall_and_collision_on_the_old_direction_are_rejected():
    args = ((2024., 800.), (2048., 1536.), 480., 4)
    assert np.isneginf(tap_clearances(*args, [[1890, 800]], [210], [37])[3])
    assert tap_clearances(*args, [[1990, 800]], [210], [37]).max() < 0


def situation():
    return dict(player=dict(position=dict(x=950, y=640), radius=21),
                arena=dict(width=2048., height=1536.), physics_hz=60, time_scale=1,
                combat=dict(character_id="character_soldier", move_speed=480,
                            weapons=[dict(id="weapon_double_barrel_shotgun", ready=True, range=385)]*4),
                stop_steps=2, _input_delay_s=.02,
                enemies=[dict(position=dict(x=950, y=533), radius=16,
                              velocity=dict(x=0, y=330))])


def test_timed_exit_needs_supported_clock_loaded_guns_and_two_escape_paths():
    risks = [HazardRisk()]*9
    state = situation()
    exit_action = timed_volley(state, risks, 2, (), 43)
    assert exit_action == 2
    assert timed_volley(state, risks, 2, set(range(1, 9))-{2}, 43) is None
    assert timed_volley(state, risks, 2, (), 95) is None
    for changes in [dict(time_scale=2), dict(physics_hz=30), dict(stop_steps=0),
                    dict(_input_delay_s=.08), dict(attack_indicators=[{}]), dict(projectiles=[{}])]:
        assert timed_volley(dict(state, **changes), risks, 2, (), 43) is None
    state["enemies"][0]["is_elite"] = True
    assert timed_volley(state, risks, 2, (), 43) is None
    state["enemies"][0]["is_elite"] = False
    state["combat"]["weapons"] = state["combat"]["weapons"][:1]
    assert timed_volley(state, risks, 2, (), 43) is None


def test_resume_partway_through_lag_counts_only_moving_time():
    s = dict(situation(), stop_exit=4, action_timing=[0, 100], physics_frame=101,
             _input_delay_s=2/60.)
    assert input_lead(s, 0) == pytest.approx((2/60., 240., 0.))
    s["physics_frame"] += 1
    assert input_lead(s, 0) == pytest.approx((2/60., 480., 0.))


def test_tap_is_a_single_packet_and_reconnect_cannot_replay_the_old_plan(monkeypatch):
    sent = []
    client = BridgeClient()
    monkeypatch.setattr(client, "_send_unchecked", lambda m, timeout: sent.append(m))
    client._write_final_action(0, 12, stop_exit=6)
    assert sent == [dict(action_message(0, 12), stop_exit=6)]
    assert client._last_action == action_message(0, 12)
    for action, end in ((1, 2), (0, 9), (0, -1)):
        with pytest.raises(BridgeProtocolError):
            action_message(action, 12, stop_exit=end)
