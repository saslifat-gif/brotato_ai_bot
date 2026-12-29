import pytest

from v4.reward import BullTravelReward


def state(i, x, hp=10, wave=9):
    return dict(phase="combat", wave={"number": wave}, physics_frame=3*i, physics_hz=60,
                player=dict(position=dict(x=x, y=600), health=hp, max_health=20))


def travel(last=200, hp=10, **changes):
    reward = BullTravelReward()
    info = dict(applied_action=4, requested_action=4)
    for i in range(9):
        reward.step(state(i, i*20), state(i+1, (i+1)*20), info)
    return reward.step(state(9, 180, hp), state(10, last), dict(info, **changes))


def test_recovery_travel_requires_net_progress_and_low_health():
    assert travel() == pytest.approx(.18)
    assert travel(last=180) == travel(last=160) == 0.
    assert travel(hp=17) == 0.
    assert 0 < travel(hp=14) < travel()


@pytest.mark.parametrize("changes", [dict(applied_action=1), dict(requested_action=0),
                                     dict(hazard_projectile_risk=.1), dict(hazard_indicator_risk=3.)])
def test_unsafe_or_overridden_travel_earns_nothing(changes):
    assert travel(**changes) == 0.


def test_no_progress_credit_across_shop_or_gap():
    reward = BullTravelReward()
    info = dict(applied_action=4, requested_action=4)
    for i in range(12):
        value = reward.step(state(i, i*20), state(i+1, (i+1)*20), info)
    assert value > 0
    assert reward.step(state(14, 280), state(15, 300), info) == 0
    assert reward.step(state(15, 300), state(16, 900, wave=10), info) == 0


def test_recovery_speed_does_not_pay_for_avoidable_contact():
    from types import SimpleNamespace

    def score(risk, floor, hp=10):
        alternatives = [SimpleNamespace(enemy_total=v) for v in (floor, risk)]
        return travel(hp=hp, hazard_enemy_risk=risk, reward_alternatives=alternatives)

    assert score(4, 4) == travel()
    assert score(4, 1) == pytest.approx(-.06)
    assert score(4, 1) < score(2, 1) < score(1, 1)
    assert score(4, 1, hp=20) == 0.
