"""Native retry can remain visible for a frame with only Cancel enabled."""


def test_pending_confirm_never_cancels():
    # The trainer's live imports need the Windows game installation.
    import sys
    from pathlib import Path
    import os
    import pytest
    if not os.environ.get("APPDATA") or not list((Path(os.environ["APPDATA"])/"Brotato").glob("765*/run_v3_2.json")):
        pytest.skip("Windows practice environment required")
    streams = sys.stdout, sys.stderr
    try:
        from train import PracticeShop
    finally:
        sys.stdout, sys.stderr = streams
    bot = PracticeShop(build_profile="ranged_sustain")
    confirm = dict(role="restart", name="ConfirmButton", id="/root/UI/RetryWave/Menu/ConfirmButton", enabled=True)
    cancel = dict(role="restart", name="CancelButton", id="/root/UI/RetryWave/Menu/CancelButton", enabled=True)
    state = dict(phase="game_over", victory=False, wave=dict(number=14), ui=dict(actions=[confirm,cancel]))
    assert bot.decide(state) == confirm
    confirm["enabled"] = False
    assert bot.decide(state) is None
    bot.reset_episode()
    confirm["enabled"] = True
    assert bot.decide(state) == confirm
