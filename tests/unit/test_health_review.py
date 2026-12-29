from tools.launch.health_review import possible_cost, summarize


ACTIVE = {"item_blood_donation": 1}


def drop(tick=11, **values):
    return dict(dict(tick=tick, wave=3, lost=1, seconds_left=9.015, after_left=8.97,
                     contacts=[]), **values)


def test_countdown_needs_item_one_point_and_uncontested_crossing():
    assert possible_cost(drop(), ACTIVE)
    assert not possible_cost(drop(), {})
    for change in (dict(lost=2), dict(contacts=[{"id":"x"}]), dict(after_left=9.01),
                   dict(after_left=9.2), dict(after_left=8.7), dict(seconds_left=None)):
        assert not possible_cost(drop(**change), ACTIVE)
    assert possible_cost(drop(after_left=None), ACTIVE)
    assert not possible_cost(drop(after_left=None, seconds_left=9.18), ACTIVE)


def test_only_one_bucket_per_drop_and_contact_with_no_change_is_retained():
    start = dict(wave=3, tick=10, hp=40, max_hp=40, hp_regained=2, left=12, tactic_items=ACTIVE)
    end = dict(start, tick=16, hp=34, hp_regained=4, left=8)
    events = [drop(t) for t in (10, 11, 17)] + [drop(12, lost=5), drop(16, lost=2), drop(13, wave=2)]
    impact = dict(wave=3, tick=12, hp_before=39, hp_after=34, cap_before=40, cap_after=40)
    flat = dict(impact, tick=15, hp_before=34)
    row = summarize(start, end, events, [impact, flat])
    assert row["drops"] == 3 and row["lost"] == 8 and row["regained"] == 2
    assert row["groups"] == 2 and row["flat_groups"] == 1
    assert row["concurrent_hp"] == 5 and row["periodic"] == 1 and row["other_hp"] == 2
    assert summarize(start, end, events, None)["groups"] is None
    assert summarize(start, end, events, [])["groups"] == 0
    overlap = dict(impact, tick=11, hp_after=38)
    assert summarize(start, end, events, [overlap])["periodic"] == 0
    heal = dict(flat, contacts=[dict(id="res://bullet_medical/turret_healing/bullet_turret_healing.tscn")])
    mixed = dict(impact, contacts=heal["contacts"]+[dict(id="pursuer")])
    split = summarize(start, end, events, [mixed, heal])
    assert split["groups"] == 1 and split["concurrent_hp"] == 5
    assert split["healing_groups"] == 1 and split["flat_groups"] == 0
