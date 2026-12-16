import json

import pytest

from brotato_ai.control.arbiter import FinalActionArbiter
from brotato_ai.control.hazards import UnifiedHazardScorer, _boss_crossing_risk
from brotato_ai.control.recovery import CrowdRecoveryGuard
from brotato_ai.data.recorder import DecisionTraceLogger
from brotato_ai.domain.decisions import HazardRisk, SafetyDecision


def frame(wave=20):
    return {
        "phase": "combat", "wave": {"number": wave},
        "player": {"position": {"x": 950, "y": 540}, "health": 27, "max_health": 27},
        "combat": {"move_speed": 500},
        "enemies": [{"is_boss": True, "radius": 55, "position": {"x": 550, "y": 540},
                     "velocity": {"x": 1600, "y": 0}}],
    }


def test_charge_crosses_before_endpoint():
    shield = UnifiedHazardScorer()
    state = frame()
    risks = shield.all_risks(state)
    assert risks[0].enemy > risks[1].enemy + 5
    for action, risk in risks.items():
        assert risk.total == pytest.approx(shield.risk_breakdown(state, action).total)
    assert _boss_crossing_risk(-400, 0, -1600, 0, 108) == 0
    assert _boss_crossing_risk(-400, 0, 100, 0, 108) == 0


def controller(alternative, enabled=True):
    shield = UnifiedHazardScorer(enabled=enabled)
    guard = CrowdRecoveryGuard(shield=shield)
    risks = {a: HazardRisk(projectile=3) for a in range(9)}
    risks[0] = HazardRisk(indicator=.4)
    risks[1] = alternative
    shield.all_risks = lambda state: risks
    # A later stage has cancelled a proposed movement.
    guard.apply = lambda state, action, **kw: SafetyDecision(action, 0, 0, .4)
    return FinalActionArbiter(safety_shield=shield, crowd_recovery_guard=guard)


def test_final_idle_after_recovery_and_trace(tmp_path):
    arb = controller(HazardRisk(indicator=.35))
    traces = [arb.apply(frame(), 1, control_interval_ms=50) for _ in range(5)]
    assert [x.decision.applied_action for x in traces] == [0, 0, 0, 0, 1]
    path = tmp_path / "decisions.jsonl"
    logger = DecisionTraceLogger(path)
    logger.record(traces[-1])
    logger.close()
    record = json.loads(path.read_text())
    assert record["decision_source"] == "idle_escape"
    assert record["wave_number"] == 20
    assert record["dangerous_idle_ms"] == 200
    assert record["recovery_action"] == 0 and record["final_action"] == 1
    assert len(record["action_risks"]) == 9


@pytest.mark.parametrize("alternative", [
    HazardRisk(projectile=.1), HazardRisk(boundary=.1),
    HazardRisk(enemy=.1), HazardRisk(indicator=.41),
])
def test_no_forced_move_into_another_danger(alternative):
    arb = controller(alternative)
    for _ in range(12):
        assert arb.apply(frame(), 0, control_interval_ms=50).decision.applied_action == 0


def test_reset_and_wave_change_clear_timer():
    arb = controller(HazardRisk())
    for wave in [19, 20]:
        for _ in range(2):
            assert arb.apply(frame(wave), 0, control_interval_ms=150).dangerous_idle_ms < 200
    arb.reset()
    assert arb.apply(frame(), 0, control_interval_ms=150).dangerous_idle_ms == 0
    disabled = controller(HazardRisk(), enabled=False)
    for _ in range(5):
        assert disabled.apply(frame(), 0, control_interval_ms=100).decision.applied_action == 0
