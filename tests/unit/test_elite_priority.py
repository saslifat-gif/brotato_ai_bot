import pytest
from brotato_ai.control.arbiter import FinalActionArbiter
from brotato_ai.control.hazards import UnifiedHazardScorer, _boss_crossing_risk, _enemy_is_boss
from brotato_ai.control.recovery import CrowdRecoveryGuard
from v4.combat_base import _enemy_is_boss as policy_boss


@pytest.mark.parametrize("flag", ["is_elite", "is_boss", "type"])
def test_priority(flag, monkeypatch):
    enemy = {flag: "elite" if flag == "type" else True,
             "position": {"x": 350, "y": 540}, "velocity": {"x": 900, "y": 0}}
    assert _enemy_is_boss(enemy) and policy_boss(enemy)
    state = {"phase": "combat", "wave": {"number": 14}, "enemies": [enemy],
             "player": {"position": {"x": 950, "y": 540}, "health": 20, "max_health": 20},
             "combat": {"move_speed": 300}}
    shield = UnifiedHazardScorer()
    arb = FinalActionArbiter(safety_shield=shield, crowd_recovery_guard=CrowdRecoveryGuard(shield=shield))
    calls = []
    monkeypatch.setattr(arb.material_tracker, "apply", lambda *a, **kw: calls.append(1) or 2)
    trace = arb.apply(state, 0)
    assert not calls and trace.pickup_suppressed and trace.boss_context["player"] == (950, 540)
    for action, risk in trace.all_risks.items():
        assert risk.total == pytest.approx(shield.risk_breakdown(state, action).total)
    state["enemies"] = []
    assert not arb.apply(state, 0).pickup_suppressed and calls


def test_incoming_charge():
    assert _boss_crossing_risk(-600, 0, 900, 0, 108) > 3
    assert _boss_crossing_risk(-600, 0, -900, 0, 108) == 0
    assert _boss_crossing_risk(-600, 200, 900, 0, 108) == 0
    assert not _enemy_is_boss({"is_elite": True, "dead": True})
