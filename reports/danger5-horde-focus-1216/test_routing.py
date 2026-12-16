import pytest
from routing import branch, finished


def state(n=14, horde=False, enemy=None, **more):
    return dict(phase="combat", wave=dict(number=n, is_horde=horde),
                enemies=[enemy] if enemy else [], **more)


@pytest.mark.parametrize("n", [1, 5, 11, 12, 14, 18, 20])
def test_no_wave_number_heuristics(n):
    assert branch(state(n)) == "frozen"
    assert branch(state(n, True)) == "horde"


def test_boss_priority_and_no_menu_training():
    assert branch(state(14, True, dict(is_elite=True))) == "boss"
    assert branch(state(18, False, dict(is_boss=True))) == "boss"
    assert branch(state(14, True, dead=True)) == "frozen"
    assert branch(state(14, True, victory=True)) == "frozen"
    assert branch(dict(state(14, True), phase="shop")) == "frozen"
    assert branch(state(14, "false")) == "frozen"


def test_no_advantage_leaks_across_attempts_or_different_policies():
    h = state(14, True)
    assert not finished(h, h, False, False)
    assert finished(h, state(15, True), False, False)
    assert finished(h, state(14, True, dict(is_elite=True)), False, False)
    assert finished(h, state(14), False, False)
    assert finished(h, h, True, False)
    assert finished(h, h, False, True)
