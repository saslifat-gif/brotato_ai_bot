import pytest

from brotato_ai.domain.actions import MoveAction
from v4.reward import proposal_reward, wall_terms


def arena(x, y):
    return {"phase": "combat", "arena": {"width": 2048, "height": 1536},
            "combat": {"move_speed": 480}, "player": {"position": {"x": x, "y": y}}}


@pytest.mark.parametrize("x,y,action,loss", [
    (24, 500, MoveAction.LEFT, 1.),
    (34, 500, MoveAction.LEFT, .25),
    (44, 500, MoveAction.LEFT, 0.),
    (24, 500, MoveAction.DOWN_LEFT, .5),
    (24, 1524, MoveAction.DOWN_LEFT, 1.),
    (2024, 36, MoveAction.UP_RIGHT, 1.),
    (24, 500, MoveAction.DOWN, 0.),
    (24, 500, MoveAction.IDLE, 0.),
    (24, 500, MoveAction.RIGHT, 0.),
])
def test_projected_clipping(x, y, action, loss):
    assert wall_terms(arena(x, y), action)[1] == pytest.approx(loss)


def test_corner_pressure_costs_more_than_holding_still():
    def score(action):
        return proposal_reward(arena(24, 1524), {"requested_action": action}, -2.)
    assert score(MoveAction.DOWN_LEFT) < 0 < score(MoveAction.IDLE) < score(MoveAction.UP_RIGHT)


def test_projectile_cost_ignores_common_exposure_and_caps_severity():
    from types import SimpleNamespace

    def score(risk, baseline):
        choices = [SimpleNamespace(projectile_total=s, indicator=0, enemy_total=0)
                   for s in (baseline, risk)]
        return proposal_reward(arena(500, 500), {
            "requested_action": MoveAction.RIGHT,
            "reward_alternatives": choices,
            "hazard_projectile_risk": risk,
        }, -2.)

    assert score(6, 6) == score(0, 0)
    assert score(2, 1) == score(1, 0)
    assert score(1, 0) > score(2, 0) > score(3, 0) == score(20, 0)
    assert .5*(score(3, 0)-score(1, 0)) == pytest.approx(-.08)


@pytest.mark.parametrize("health,delta,expected", [
    (10, 0, 0.), (10, 20, 0.), (10, -10, .04), (10, -20, .08),
    (30, -20, -.08), (30, 0, 0.),
])
def test_bull_pressure_requires_displacement_in_applied_direction(health, delta, expected):
    from v4.reward import character_reward

    before = arena(100, 500)
    before["combat"]["character_id"] = "character_bull"
    before["player"].update(health=health, max_health=40)
    before["enemies"] = [{"position": {"x": 200, "y": 500}}]
    after = dict(before, player=dict(before["player"], position={"x": 100+delta, "y": 500}))
    assert character_reward(before, after, MoveAction.LEFT) == pytest.approx(expected)


def test_bull_corner_cost_tracks_health_and_needs_two_walls_and_pressure():
    from v4.reward import character_reward

    def score(y, hp, nearby=True, loss=0):
        before = arena(24, y)
        before["combat"]["character_id"] = "character_bull"
        before["player"].update(health=hp, max_health=40)
        if nearby:
            before["enemies"] = [{"position": {"x": 100, "y": y}}]
        after = dict(before, player=dict(before["player"], health=hp-loss))
        return character_reward(before, after, MoveAction.IDLE)

    assert score(36, 10) == pytest.approx(-.25)
    assert score(111, 10) == score(36, 20) == pytest.approx(-.125)
    assert score(36, 30) == score(200, 10) == score(36, 10, nearby=False) == 0.
    assert score(36, 30, loss=1) == pytest.approx(.08-45/40)
    assert score(36, 10, loss=1) == pytest.approx(-.25-45/40)


def test_wall_pressure_requires_one_jointly_feasible_alternative():
    from types import SimpleNamespace

    def risk(shot, enemy, indicator, wall):
        return SimpleNamespace(projectile_total=shot, enemy_total=enemy,
                               indicator=indicator, boundary_total=wall)

    def score(extra, action=MoveAction.LEFT):
        return proposal_reward(arena(24, 500), dict(
            requested_action=action, hazard_projectile_risk=1., hazard_enemy_risk=1.,
            hazard_indicator_risk=1., hazard_boundary_risk=4.,
            reward_alternatives=[risk(1, 1, 1, 4), *extra]), -1.)

    separate = [risk(2, 1, 1, 0), risk(1, 2, 1, 0), risk(1, 1, 2, 0)]
    assert score(separate) == score([])
    assert score([risk(1, 1, 1, 2)]) == pytest.approx(score([])-.08)
    assert score(separate+[risk(1, 1, 1, 0)]) == pytest.approx(score([])-.16)
    assert score([risk(1, 1, 1, 0)], MoveAction.UP) == score([], MoveAction.UP)


def test_bull_reserve_repayment_and_low_health_kill_value():
    from v4.reward import character_reward

    def step(hp, after_hp, kills=0, materials=0):
        before = arena(300, 500)
        before["combat"]["character_id"] = "character_bull"
        before["player"].update(health=hp, max_health=63)
        after = dict(before, player=dict(before["player"], health=after_hp),
                     counters=dict(kills=kills, materials=materials))
        return character_reward(before, after, MoveAction.IDLE)

    assert step(52, 37) == pytest.approx(-10-3*15/63)
    assert step(52, 37) + step(37, 52) == pytest.approx(0)
    assert step(63, 59) == pytest.approx(-3*4/63)
    assert 0 < step(4, 4, 1) < step(40, 40, 1) < step(60, 60, 1)
    # Six groups preserve per-step kill limits. Check even if the
    # kills and materials all accrue before the HP decline.
    assert step(52, 37) + 5*step(52, 52, 8, 8) + step(52, 52, 4, 4) < 0
