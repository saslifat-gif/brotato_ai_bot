"""Only geometric tracking, with no game, policy or training process."""

import pytest

from v4.streamer_projectiles import ShotTracker


def state(frame, wave=20):
    return dict(wave={"number": wave}, physics_frame=frame, physics_hz=60,
                time_scale=1, published_at_ms=frame * 20)


def shot(uid, x, y, **overrides):
    return dict(dict(runtime_id=uid, id="bullet", position=dict(x=x, y=y),
                     velocity=dict(x=0, y=0)), **overrides)


def test_fatal_shot_from_wave_20_uses_physics_time_and_preserves_raw_velocity():
    tracker = ShotTracker()
    # Two consecutive observations of the final hit, with a change of shot order.
    first = shot("a", 1402.553711, 1074.428589)
    last = shot("a", 1411.415771, 1115.982178)
    assert tracker.observe(state(67218), [first, shot("b", 123, 9)]) == {}
    v = tracker.observe(state(67220), [shot("b", 126, 13), last])
    assert v["a"] == pytest.approx(dict(x=265.8618, y=1246.60767))
    assert v["b"] == pytest.approx(dict(x=90, y=120))
    assert last["velocity"] == dict(x=0, y=0)
    assert tracker.measured == 2


def test_keep_reported_velocity_and_clear_history_when_identity_is_uncertain():
    tracker = ShotTracker()
    tracker.observe(state(1, 19), [shot("a", 0, 0)])
    assert not tracker.observe(state(4), [shot("a", 4, 5)])
    assert not tracker.observe(state(7), [shot("a", 8, 5, velocity=dict(x=50, y=-20))])
    assert tracker.reported == 1
    tracker.observe(state(10), [])
    assert not tracker.observe(state(13), [shot("a", 30, 20)])
    assert not tracker.observe(state(13), [shot("a", 45, 20)])
    assert not tracker.observe(state(40), [shot("a", 47, 20)])
    assert not tracker.observe(state(43), [shot("", 50, 20)])
    assert not tracker.observe(state(46), [shot("", 65, 20)])


def test_pooled_object_reset_and_stationary_shots_do_not_create_velocity():
    tracker = ShotTracker()
    tracker.observe(state(10), [shot("a", 2, 2, time_to_live=.1)])
    assert not tracker.observe(state(12), [shot("a", 8, 7, time_to_live=3)])
    assert not tracker.observe(state(15), [shot("a", 1000, 7)])
    assert not tracker.observe(state(17), [shot("a", 1000, 7)])
    assert tracker.rejected == 2
    assert tracker.observe(state(20), [shot("a", 990, 7)])["a"]["x"] == -200
