import json

import pytest

from tools.launch.control_timing import measures, samples, summary


def example(**params):
    return dict(dict(wave=5, tick=123, sequence=6, frame=60, accepted_frame=61, read_frame=62,
                     next_frame=63, physics_hz=60, action=4, speed=504,
                     enemies=20, start_ms=1000, published_ms=1005, accepted_ms=1015,
                     read_ms=1028, next_ms=1050, prediction_us=380,
                     decision_us=4110, decision_to_wire_us=4410), **params)


def test_one_interval_has_three_different_clocks():
    m, = measures([example()])
    assert m["old_steps"] == 1 and m["new_steps"] == 2
    assert m["first_position_ms"] == pytest.approx(1000 / 30)
    assert m["inference_ms"] == .38 and m["selector_ms"] == 4.11
    assert m["send_overhead_ms"] == .3 and m["publication_to_read_ms"] == 23
    assert m["snapshot_to_read_ms"] == 28 and m["publication_gap_ms"] == 45
    assert m["two_steps_by_next_sample"] and not m["two_steps_before_next_sample"]
    assert "held_steps" not in m and "event_old_steps" not in m


def test_uniform_event_phases_use_joint_samples_not_sum_of_percentiles(tmp_path):
    rows = [example(), example(frame=63, accepted_frame=65, read_frame=66, next_frame=66,
                               published_ms=1050, next_ms=1100, tick=124, action=8, sequence=7),
            example(frame=66, accepted_frame=67, read_frame=68, next_frame=69,
                    published_ms=1100, next_ms=1150, tick=125, action=0, sequence=8)]
    path = tmp_path / "control-timing.jsonl"
    path.write_text(json.dumps({"columns": list(rows[0]), "rows": [list(r.values()) for r in rows]})
                    + '\n{"columns":')
    a, b, c = measures(samples(path))
    assert b["event_old_steps"] == [2, 3, 4] and c["event_old_steps"] == [1, 2, 3]
    assert b["coast_distance"] == pytest.approx(16.8)
    assert b["held_steps"] == 4 and b["held_distance"] == pytest.approx(33.6)
    assert not b["two_steps_by_next_sample"]
    s = summary([a, b, c])
    assert s["event_old_steps"]["histogram"] == {1: 1, 2: 2, 3: 2, 4: 1}
    assert s["held_steps"]["n"] == 2 and s["changed"] == 1.


def test_turn_position_is_an_independent_check_on_the_accepted_frame():
    b = example(frame=63, accepted_frame=64, read_frame=65, next_frame=66,
                published_ms=1050, next_ms=1100, tick=124, action=1, sequence=7,
                early=True, in_physics=True, state_us=1300, bookkeeping_us=720,
                dx=8.4, dy=-16.8)
    t = list(measures([example(), b]))[-1]
    assert t["turn_matched"] and t["turn_error_steps"] == 0 and t["early"]
    assert t["state_ms"] == 1.3 and t["bookkeeping_ms"] == .72
    t = list(measures([example(), dict(b, dx=0., dy=-25.2)]))[-1]
    assert t["turn_matched"] and t["turn_error_steps"] == -1
    t = list(measures([example(), dict(b, dx=6., dy=-10.)]))[-1]
    assert not t["turn_matched"] and "turn_error_steps" not in t


def test_durations_distinguish_thread_time_and_collection_overlap():
    row, = measures([example(prediction_us=62000, prediction_cpu_us=3100, prediction_gc=2,
                             predict_during_update=True, forecast_s=.012, projectile_ms=6)])
    assert row["inference_ms"] == 62. and row["inference_cpu_ms"] == 3.1
    assert row["inference_off_cpu_ms"] == pytest.approx(58.9)
    assert row["forecast_error_ms"] == pytest.approx(1000/60-12.)
    assert row["collection_during_inference"] and row["predict_during_update"]
    assert row["projectile_ms"] == 6


def test_two_step_stop_can_end_after_the_observation_without_a_new_prediction():
    # At tick 124 the old rightward command holds for two steps and the
    # first stationary step follows. Next snapshot still has one left.
    b = example(frame=63, accepted_frame=65, read_frame=66, next_frame=66,
                published_ms=1050, next_ms=1100, tick=124, action=0, sequence=7,
                stop_exit=1, dx=16.8, dy=0., in_range=5, ready=4)
    c = example(frame=66, accepted_frame=68, read_frame=69, next_frame=69,
                published_ms=1100, next_ms=1150, tick=125, action=3, sequence=8,
                dx=-8.4, dy=-8.4)
    _, stop, move = measures([example(), b, c])
    assert stop["stopped_when_ready"] and not stop["pickup_when_ready"]
    assert stop["stop_position_error"] < 1e-6 and move["stop_position_error"] < 1e-6
    assert move["stop_duration_steps"] == 2 and move["planned_exit_steps"] == 1
    assert move["coast_distance"] == pytest.approx(8.4)
    assert "turn_matched" not in stop and "turn_matched" not in move


@pytest.mark.parametrize("change", [dict(wave=6), dict(sequence=8),
                                    dict(published_ms=1051), dict(frame=64)])
def test_missing_pair_does_not_invent_an_input_or_phase(change):
    row = example(frame=63, accepted_frame=65, read_frame=66, next_frame=66,
                  published_ms=1050, next_ms=1100, tick=124, action=8, sequence=7)
    row.update(change)
    first, second = measures([example(), row])
    assert "held_steps" not in second and "event_old_ms" not in second
    assert not list(measures([example(accepted_frame=59), example(accepted_frame=63)]))
