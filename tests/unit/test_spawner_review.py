from copy import deepcopy

from tools.launch.spawner_review import groups


def frames():
    first = dict(wave=14, left=34., deaths=[("a", "spawner", 710, 500)],
                 targets=[],
                 range=145, x=600, y=500, action=0, warnings=0, wallet=6)
    data = [first] + [dict(first, left=34.-i*.05, deaths=[], wallet=6+i, targets=[])
                      for i in range(1, 47)]
    data[21]["targets"] = [("b", 702, 510), ("c", 715, 510), ("d", 715, 500)]
    data[23]["deaths"] = [("c", "junkie", 710, 550), ("d", "junkie", 720, 500)]
    return data


def test_close_pass_counts_exact_id_matches_and_separates_pausing():
    rows = frames()
    old = deepcopy(rows)
    r, = groups(rows, [dict(wave=14, seconds_left=33.4, lost=15),
                       dict(wave=15, seconds_left=33.4, lost=12)])
    assert rows == old and r["reason"] == "near" and r["hp_lost"] == 15
    assert r["deaths"] == 2 and r["stopped"] > .35 and r["wallet_delta"] == 46
    assert r["arrival_delay"] == 1.05
    for s in rows[1:]:
        s.update(action=7, x=350)
    r, = groups(rows)
    assert r["reason"] == "away" and r["stopped"] == 0
    # Count a target killed on its first observed tick exactly once.
    rows[21]["targets"] = rows[21]["targets"][:2]
    rows[21]["deaths"].append(rows[23]["deaths"].pop())
    r, = groups(rows)
    assert r["deaths"] == 2


def test_split_exclusions_are_explicit_and_do_not_invent_deaths():
    rows = frames()
    rows[21]["targets"] = rows[21]["targets"][1:]
    r, = groups(rows)
    assert r["reason"] == "uncertain" and r["candidates"] == 2
    r, = groups(frames()[:26])
    assert r["reason"] == "partial" and "deaths" not in r
    rows = frames()
    rows[1]["deaths"].append(("extra", "spawner", 660, 540))
    assert [s["reason"] for s in groups(rows)] == ["overlap", "overlap"]
    rows = frames()
    rows[0]["range"] = 0
    r, = groups(rows)
    assert r["reason"] == "timer_or_distance"


def test_enemy_pool_can_reuse_a_dead_object_in_the_same_wave():
    rows = frames()
    rows[24]["deaths"] = [("b", "junkie", 722, 566)]
    fresh = frames()
    for r in fresh:
        r["left"] -= 4
    a, b = groups(rows + fresh)
    assert a["deaths"] == 3 and b["deaths"] == 2
    assert a["parent"] != b["parent"]

