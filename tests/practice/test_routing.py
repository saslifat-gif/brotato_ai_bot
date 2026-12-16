import pytest

from v4.practice.routing import branch, finished, retry_action, targets


def state(n=14, horde=False, enemy=None, **more):
    return dict(
        phase="combat",
        wave=dict(number=n, is_horde=horde),
        enemies=[enemy] if enemy else [],
        **more,
    )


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


def test_never_use_the_specialist_for_ordinary_enemy_or_dead_elite():
    assert not targets(state(11, False, {"is_elite": True, "dead": True}))
    assert not targets(state(20, False, {}))
    assert targets(state(20, False, {"is_boss": True,"id":"butcher"})) == ["butcher"]
    assert not targets(state(20, False, {"is_boss": True,"id":"butcher"}, dead=True))


def test_retry_only_enabled_game_over_action():
    bridge = dict(
        id="bridge://restart_wave", name="BridgeRestartWave", enabled=True, role="restart"
    )
    retry = dict(id="/Main/RetryWave/yes", name="ConfirmButton", enabled=True, role="restart")
    s = dict(state(11, dead=True), phase="game_over")
    s["ui"] = {"actions": [bridge, retry]}
    assert retry_action(s) is retry
    retry["enabled"] = False
    assert retry_action(s) is bridge
    s["phase"] = "shop"
    assert retry_action(s) is None
