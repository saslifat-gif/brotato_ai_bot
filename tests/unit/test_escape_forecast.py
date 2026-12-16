import math

import pytest

from brotato_ai.control.hazards import UnifiedHazardScorer, _escape_forecast


def enemy(x, y, vx=0, vy=0):
    return {"position": {"x": x, "y": y}, "velocity": {"x": vx, "y": vy}, "radius": 25}


def test_crossing_before_endpoint_is_detected():
    crossing = enemy(200, 300, 1200)
    state = {"arena": {"width": 1000, "height": 800},
             "player": {"position": {"x": 500, "y": 300}, "radius": 25},
             "enemies": [crossing], "combat": {"move_speed": 400}}
    scorer = UnifiedHazardScorer()
    risks = scorer.all_risks(state)
    assert risks[0].enemy >= 5
    assert risks[2].enemy < .01
    assert scorer.apply(state, 0).applied_action != 0
    for action, risk in risks.items():
        assert risk.total == pytest.approx(scorer.risk_breakdown(state, action).total)


def test_approaching_crowd_leaves_diagonal_exit():
    enemies = [enemy(270, 95, -230), enemy(95, 270, 0, -230)]
    risks = _escape_forecast(enemies, 125, 125, 400, 25, 1000, 800)
    assert risks[8] < risks[0] < risks[5]
    assert risks[2] > risks[8] and risks[4] > risks[8]


def test_wall_and_closing_lanes_before_contact():
    enemies = [enemy(300, 80, -180), enemy(270, 220, -180, -80)]
    risks = _escape_forecast(enemies, 125, 125, 400, 25, 1000, 800)
    assert risks[2] == 0 and risks[0] > 0
    assert risks[5] > risks[0]
    mirror = [enemy(700, 80, 180), enemy(730, 220, 180, -80)]
    opposite = _escape_forecast(mirror, 875, 125, 400, 25, 1000, 800)
    assert list(opposite) == pytest.approx([risks[i] for i in (0, 1, 2, 4, 3, 6, 5, 8, 7)])


def test_clear_center_is_safer_than_running_at_a_ring():
    ring = [enemy(500 + 150 * math.cos(i*math.pi/4), 400 + 150 * math.sin(i*math.pi/4))
            for i in range(8)]
    risks = _escape_forecast(ring, 500, 400, 400, 25, 1000, 800)
    assert risks[0] < min(risks[1:])


def test_no_extra_collision_charge_for_dead_receding_or_boss():
    for group in ([], [dict(enemy(300, 300, 950), dead=True)],
                  [enemy(200, 300, -900)], [dict(enemy(200, 300, 1200), is_boss=True)]):
        assert not _escape_forecast(group, 500, 300, 400, 25, 1000, 800).any()
