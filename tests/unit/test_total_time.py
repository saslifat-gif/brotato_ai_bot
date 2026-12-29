import json

import pytest

from tools.launch.decision_chat import layout
from tools.launch.total_time import clock, previous_time, reminder


def test_two_timers_fit_in_bubble():
    assert clock(86461) == "24:01:01"
    assert layout(reminder(300, 375.8 + 291.2))[1] == [
        "直播时长 00:05:00。", "累计游玩 00:11:07"
    ]


def test_count_previous_gameplay_once(tmp_path):
    for session, parent, seconds in (("a", None, 375.8), ("b", "a", 31), ("c", "b", 42)):
        folder = tmp_path / session
        (folder / "match-001").mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"continued_from": parent}))
        (folder / "match-001/status.json").write_text(json.dumps({"elapsed": seconds}))
    assert previous_time(tmp_path / "c") == 406.8
    (tmp_path / "a/config.json").write_text('{"continued_from": "c"}')
    with pytest.raises(ValueError):
        previous_time(tmp_path / "c")


def test_arena_summary_only_for_the_fixed_player(tmp_path):
    from tools.launch.total_time import arena_summary
    parent, child = tmp_path/'parent', tmp_path/'child'
    parent.mkdir()
    child.mkdir()
    p = parent/'arena-progress.json'
    p.write_text(json.dumps(dict(phase='ready',episodes=2160000,survival=.9901)))
    cfg = dict(continued_from='parent',arena_trial=dict(mode='arena_only'))
    (child/'config.json').write_text(json.dumps(cfg))
    assert arena_summary(child) is None
    cfg['inference_only']=True
    (child/'config.json').write_text(json.dumps(cfg))
    message = arena_summary(child)
    assert '99.01%' in message and '2,160,000' in message
    assert len(layout(message)[1]) <= 2
    p.write_text(json.dumps(dict(phase='fallback')))
    assert arena_summary(child) is None
