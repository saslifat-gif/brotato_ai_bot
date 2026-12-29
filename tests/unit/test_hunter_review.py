"""Search fees, retained interest and one-purchase budget constraints."""
import pytest

from tools.launch.hunter_review import threshold


def test_incremental_interest_and_immediate_purchase():
    # 191 becomes 229. A 13 refresh leaves 213. Buying at 45 incurs
    # 54 after the refresh. A 40 purchase instead would cost 48.
    row = threshold(191, 13, 40, 5.8, 45, 12., value=.10, interest=20)
    assert row["save_or_buy"] == pytest.approx(1.)
    assert row["fee_cost"] == pytest.approx(1.6)
    assert row["target_surplus"] == pytest.approx(6.6)
    assert row["required"] == pytest.approx(2.6/6.6)


def test_saving_can_dominate_an_immediate_item_and_a_certain_success():
    assert threshold(60, 5, 50, -1, 30, 3, value=.10)["required"] is None
    row = threshold(60, 5, 50, -1, 30, 3.1, value=.10)
    assert row["save_or_buy"] == 0
    assert row["required"] == pytest.approx(5.)


def test_free_roll_and_unaffordable_target():
    assert threshold(60, 0, 40, 1., 60, 8., value=.1)["required"] == 0
    with pytest.raises(ValueError):
        threshold(60, 1, 40, 1., 60, 8., value=.1)
