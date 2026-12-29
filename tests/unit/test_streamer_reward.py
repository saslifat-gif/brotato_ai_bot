import pytest
from v4.reward import character_reward


def score(previous=0, displacement=0, proposed=0, nearest=400, risk=0, wave=4, hp=15, frames=18, cash=30, projectile_risk=0.):
    before = dict(phase="combat", player=dict(health=15, max_health=15, position=dict(x=500, y=500)),
                  counters=dict(materials=cash),
                  combat=dict(character_id="character_streamer",
                              weapons=[dict(id="weapon_slingshot", range=300)]),
                  enemies=[dict(position=dict(x=500+nearest, y=500))],
                  projectile_paths=dict(action_risk=[risk]), action_timing=[previous],
                  wave=dict(number=wave))
    after = dict(before, player=dict(health=hp, max_health=15, position=dict(x=500+displacement, y=500)))
    return character_reward(before, after, 0, proposed=proposed, log_probability=-2., held_frames=frames,
                            projectile_risk=projectile_risk)


def test_voluntary_idle_requires_actual_hold_for_continuation_credit():
    assert score() == pytest.approx(.24)
    assert score(previous=4) == pytest.approx(.04)
    assert score(displacement=1) == score(previous=4)
    assert score(proposed=4) == 0.


@pytest.mark.parametrize("condition", [dict(projectile_risk=.1), dict(risk=.1), dict(nearest=300), dict(wave=20), dict(hp=14)])
def test_no_banking_credit_when_exposed_or_in_range(condition):
    assert score(**condition) <= 0.


def test_hold_shaping_grows_and_stays_bounded():
    assert score(frames=0) < score(frames=6) < score(frames=12) < score(frames=15)
    assert score(frames=24) == score(frames=90)


def test_voluntary_clock_breaks_at_motion_override_or_wave_change():
    from v4.reward import voluntary_hold

    before = dict(phase="combat", wave=dict(number=2), player=dict(position=dict(x=11, y=20)),
                  physics_frame=90)
    after = dict(before, physics_frame=93)
    assert voluntary_hold(before, after, 0, 0, 9) == 12
    assert voluntary_hold(before, after, 0, 1, 9) == 0
    assert voluntary_hold(before, after, 2, 0, 9) == 0
    assert voluntary_hold(before, dict(after, wave=dict(number=3)), 0, 0, 9) == 0
    assert voluntary_hold(before, dict(after, physics_frame=150), 0, 0, 9) == 0
    assert voluntary_hold(before, dict(after, player=dict(position=dict(x=11, y=21))), 0, 0, 9) == 0


def test_income_shaping_uses_whole_material_breakpoints_and_caps():
    assert score(frames=60, cash=66) < score(frames=60, cash=67)
    assert score(frames=120, cash=167) == score(frames=120, cash=834)
    assert score(frames=120, cash=834, projectile_risk=.2) == 0
