import pytest

from v4.reward_audit import RewardAudit


@pytest.mark.parametrize("remaining,expected", [
    ([], "trained"), ([(False, 5, -1)], "inference"),
    ([(False, 5, -1), (True, -20, 1)], "partial"),
])
def test_final_step_coverage(remaining, expected):
    audit = RewardAudit(2)
    for step in [(True, 2, 3), (True, 1, 4), *remaining]:
        audit.record(*step)
    result = audit.finish(2 + int(len(remaining) == 2), 1, int(bool(remaining)))
    assert result["last_decision"] == expected
    assert result["trained_universal"] == 3
    assert result["trained_character"] == 7
    assert result["partial_universal"] == (-20 if expected == "partial" else 0)


def test_inconsistent_accounting_cannot_claim_training():
    audit = RewardAudit(2)
    audit.record(True, 1, 1)
    assert "error" in audit.finish(2, 1, 0)
