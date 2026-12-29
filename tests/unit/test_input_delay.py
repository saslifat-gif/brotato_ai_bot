import pytest

from brotato_ai.control.input_delay import InputDelay, MovementClock, processing_forecast
from brotato_ai.control.trajectory import Orbit, avoid_contact, input_lead
from brotato_ai.domain.state import StateSnapshot
from tools.launch.lead_error import displacement_error, forecasts, paired_sensitivity, score


def step(i, old, action, wave=1):
    return dict(wave=wave, tick=i, sequence=2+i, frame=60+3*i,
                published_ms=1000+i*50, next_frame=63+3*i, next_ms=1050+i*50,
                accepted_frame=60+3*i+old, action=action, physics_hz=60, speed=480.)


def test_phase_uses_changes_not_absolute_epoch():
    a, b = InputDelay(), InputDelay()
    assert a.observe(100, 6, 60) is None
    assert b.observe(10100, 700, 60) is None
    assert a.observe(140, 8, 60, 2) == pytest.approx(1.125 + .2)
    assert b.observe(10140, 702, 60, 2) == pytest.approx(1.325)
    assert a.observe(190, 11, 60, 1) == pytest.approx(b.observe(10190, 705, 60, 1))


def test_phase_limits_single_outlier_and_resets():
    d = InputDelay()
    d.observe(100, 6, 60)
    assert d.observe(3000, 8, 60, 1000) == 2.5
    assert d.observe(3100, 180, 60) is None
    assert d.observe(3150, 183, 60, 1) == pytest.approx(1.)


def test_processing_time_can_use_only_prior_confirmation_and_current_observed_work():
    first = dict(step(0, 1, 4), read_ms=1033, read_frame=62, accepted_ms=1016)
    nxt = dict(step(1, 1, 3), start_ms=1040, pre_route_us=8000)
    # Counterfactual acceptance times of the current command change the
    # residual by one step. The forecast itself cannot anticipate them.
    x, = forecasts([first, dict(nxt, accepted_frame=63, accepted_ms=1050)])
    y, = forecasts([first, dict(nxt, accepted_frame=64, accepted_ms=1078)])
    assert x["errors"]["processing"] + y["errors"]["processing"] == pytest.approx(16.)
    z, = forecasts([first, dict(nxt, accepted_frame=63, pre_route_us=10000)])
    assert z["errors"]["processing"] - x["errors"]["processing"] == pytest.approx(16*.12*1.017)
    del nxt["pre_route_us"]
    approx, = forecasts([first, dict(nxt, accepted_frame=63, state_us=1000,
                                    prediction_us=6200, bookkeeping_us=800)])
    assert x["errors"]["processing"] == approx["errors"]["estimated_processing"]
    assert score([x, approx])["processing"]["turns"] == 1


def test_processing_falls_back_for_missing_stale_or_inconsistent_measurements():
    params = dict(mean=1., shift=.1, hz=60, previous_steps=1, gap_ms=42, build_ms=9,
                  previous_accept_ms=15, since_read_ms=35, since_read_steps=2, pre_route_us=7300)
    assert processing_forecast(1.2, **params) != 1.2
    for change in (dict(hz=30), dict(gap_ms=100), dict(pre_route_us=None), dict(build_ms=-1),
                   dict(shift=float("nan")), dict(since_read_steps=8), dict(previous_accept_ms=96)):
        assert processing_forecast(1.2, **dict(params, **change)) == 1.2


def test_turn_error_uses_only_past_delay_and_direction_difference():
    # A full reversal has twice the cost of a stop at the same speed.
    first = step(0, 1, 4)
    early, = forecasts([first, step(1, 0, 3)])
    late, = forecasts([first, step(1, 2, 3)])
    stop, = forecasts([first, step(1, 2, 0)])
    assert early["errors"]["phase"] == late["errors"]["phase"] == 16.
    assert stop["errors"]["phase"] == 8.
    assert score([early, late])["phase"] == dict(mae=16., rms=16., p95=16.)
    assert score(forecasts([first, step(1, 0, 4)])) == {"turns": 0}


def test_same_direction_still_updates_and_gaps_restart():
    a, b = forecasts([step(0, 2, 4), step(1, 2, 4), step(2, 1, 3),
                      step(4, 1, 4, 2), step(5, 1, 3, 2)])
    assert a["errors"]["phase"] == pytest.approx((.125+.875/8.)*16.)
    assert b["errors"]["phase"] == 0.


def test_interval_residual_keeps_actual_displacement_and_clips_future_switches():
    row = dict(step(1, 2, 3), dx=7., dy=3.)
    # Two frames right and one left imply +8 horizontally in free space.
    x, = forecasts([step(0, 1, 4), row], displacement=True)
    assert x["errors"]["actual_switch"] == pytest.approx(10**.5)
    assert x["errors"]["phase"] == pytest.approx((15**2+3**2)**.5)
    assert displacement_error(4, (1, 0), (-1, 0), row) == pytest.approx((17**2+3**2)**.5)
    for missing in (dict(dx=None), dict(dy=None), dict(stop_exit=4), dict(next_frame=63)):
        assert list(forecasts([step(0, 1, 4), dict(row, **missing)], displacement=True)) == []


def test_paired_sensitivity_uses_common_turns_and_drops_whole_waves():
    rows = [dict(wave=w, errors=dict(phase=a, processing=b))
            for w, a, b in [(3, 10, 7), (3, 4, 1), (5, 1, 1.6)]]
    rows.append(dict(wave=4, errors=dict(phase=999)))
    sensitivity = paired_sensitivity(rows)
    assert sensitivity["turns"] == 3 and sensitivity["waves"] == 2
    assert sensitivity["change"]["mae"] == -1.8
    assert sensitivity["omit_one_min"]["mae"] == -3
    assert sensitivity["omit_one_max"]["mae"] == .6
    assert "omit_one_max" not in paired_sensitivity(rows[:2])
    assert paired_sensitivity(rows[-1:]) == {"turns": 0}


def live(i=0, **kwargs):
    ack = [4, 59+3*i, 985+i*50, 60+3*i, 996+i*50, True, True]
    return dict(dict(session="a", wave={"number": 1}, phase="combat", time_scale=1,
                     physics_hz=60, physics_frame=60+3*i, published_at_ms=1000+50*i,
                     action_timing=ack, sequence=i, combat={"move_speed": 480}), **kwargs)


def test_prediction_matches_chronological_replay_on_immutable_snapshots():
    clock = MovementClock()
    raw = [step(0, 2, 4), step(1, 2, 4), step(2, 1, 3)]
    record, = forecasts(raw)
    for i in range(3):
        lag = clock.forecast(StateSnapshot.from_payload(live(i)).payload, 4)
        if i == 0:
            assert lag is None
    assert abs(lag*60-1)*16 == pytest.approx(record["errors"]["phase"])
    assert input_lead(dict(live(), _input_delay_s=lag), 4, 110) == (lag, 480., 0.)
    assert input_lead(live(), 4, 110) == (.046, 480., 0.)


def test_live_processing_prediction_matches_independent_replay_after_nonuniform_steps():
    clock = MovementClock()
    raw = [dict(step(i, old, action), start_ms=990+i*50, pre_route_us=7100+200*i,
                read_ms=996+50*(i+1), read_frame=60+3*(i+1), accepted_ms=985+50*(i+1))
           for i, (old, action) in enumerate([(2, 4), (2, 4), (1, 3)])]
    # Change the final publication phase. Applying the EWMA a second
    # time, or taking the shift after the update, changes this answer.
    raw[-2]["next_ms"] += 3
    raw[-1]["published_ms"] += 3
    record, = forecasts(raw)
    for i, row in enumerate(raw):
        state = live(i, _pre_route_us=row["pre_route_us"], published_at_ms=row["published_ms"],
                     bridge_eligible_at_ms=row["start_ms"])
        lag = clock.forecast(StateSnapshot.from_payload(state).payload, 4)
    assert abs(lag*60-1)*16 == pytest.approx(record["errors"]["processing"])
    assert record["errors"]["processing"] != record["errors"]["phase"]


@pytest.mark.parametrize("change", [
    dict(_pre_route_us=None), dict(_pre_route_us=100000),
    dict(bridge_eligible_at_ms=None), dict(bridge_eligible_at_ms=1051),
    dict(bridge_eligible_at_ms=-1), dict(bridge_eligible_at_ms=980),
])
def test_invalid_elapsed_duration_or_observation_start_uses_phase(change):
    clock = MovementClock()
    assert clock.forecast(live(), 4) is None
    state = dict(live(1, _pre_route_us=8010, bridge_eligible_at_ms=1040), **change)
    assert clock.forecast(state, 4) == pytest.approx(1.125/60)


@pytest.mark.parametrize("kwargs", [
    dict(session="b"), dict(wave={"number": 2}), dict(phase="shop"), dict(sequence=2),
    dict(physics_hz=50), dict(time_scale=2), dict(physics_frame=62), dict(published_at_ms=1000),
    dict(action_timing=None), dict(action_timing=[4, 59, 1002, 61, 1010]),
    dict(action_timing=[4, 61, 1012, 62, 1011]), dict(action_timing=[2, 61, 1011, 62, 1012]),
    dict(action_timing=[4, 61, 1011, 64, 1012]), dict(action_timing=[4, None, 1011, 62, 1012]),
])
def test_unknown_or_unmatched_observation_uses_fallback(kwargs):
    clock = MovementClock()
    assert clock.forecast(live(), 4) is None
    assert clock.forecast(live(1, **kwargs), 4) is None


def test_orbit_updates_once_and_does_not_mutate_the_policy_input():
    orbit = Orbit()
    for i in range(2):
        state = live(i)
        avoid_contact(state, {}, 4, 4, orbit)
        assert "_input_delay_s" not in state
    assert orbit.input_delay_s == pytest.approx(1.125/60)
