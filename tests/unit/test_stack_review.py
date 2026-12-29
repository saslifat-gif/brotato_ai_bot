import json

import pytest

from tools.launch.stack_review import exchange, review


def test_exchange_stops_at_last_observation_and_separates_modifier_changes():
    a = dict(wave=3, left=30, hp_regained=2, kills=1, stats=dict(percent_damage=-90, attack_speed=5))
    b = dict(a, left=10, hp_regained=10, kills=21, stats=dict(percent_damage=-78, attack_speed=6))
    drops = [dict(tick=i, wave=3, seconds_left=r, lost=4) for i, r in enumerate([30, 25, 15, 9])]
    res = exchange(a, b, drops, {1:"stack", 2:"farm"})
    assert (res["drops"], res["lost"], res["regained"]) == (2, 8, 8)
    assert (res["linked"], res["stack_plan"], res["plan_loss"]) == (2, 1, 4)
    assert res["plan_base_s"] == .75
    assert res["base_s"] == 1 and res["mean_points"] == 5 and res["base_s_per_hp"] == .125
    assert (res["residual_points"], res["speed_points"], res["kills"]) == (2, 1, 20)
    assert exchange(a, b, [], {})["base_s_per_hp"] is None
    with pytest.raises(ValueError):
        exchange(b, a, [], {})


def write(path, name, *rows):
    (path / (name + ".jsonl")).write_bytes(
        b"".join(json.dumps(r).encode()+b"\n" for r in rows) + b'{"partial"')


def test_matching_uses_applied_action_and_its_previous_read(tmp_path):
    write(tmp_path, "combat", dict(wave=1, left=20), dict(wave=1, left=4))
    with pytest.raises(ValueError):
        list(review(tmp_path))
    write(tmp_path, "damage", dict(wave=1, tick=12, contacts=[dict(time=100)], seconds_left=17, lost=2))
    original, = review(tmp_path)
    assert original["linked"] == 0 and original["stack_plan"] is None
    assert original["residual_points"] is None and original["regained"] is None
    start = dict(wave=1, tick=10, sequence=3, published_ms=60, read_ms=80, frame=5, next_ms=105,
                 next_frame=8, physics_hz=60, action=0)
    end = dict(start, tick=11, sequence=4, published_ms=105, read_ms=122, frame=8)
    def match(row=end, **kwargs):
        decision = dict(wave_number=1, tick=10, final_action=0, timestamp_ms=60, battle_tactic="pack_stack")
        write(tmp_path, "decisions", dict(decision, **kwargs))
        write(tmp_path, "control-timing", dict(columns=list(start), rows=[list(start.values()), list(row.values())]))
        rec, = review(tmp_path)
        return rec["stack_plan"]
    assert match() == 1
    assert match(battle_tactic="") == 0
    assert match(timestamp_ms=61) is None and match(final_action=1) is None
    for bad in (dict(sequence=5), dict(wave=2), dict(read_ms=100), dict(read_ms=200)):
        assert match(dict(end, **bad)) is None

