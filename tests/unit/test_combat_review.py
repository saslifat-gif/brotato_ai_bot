"""Small native event traces, independent of the game and saved profile."""
import gzip
import json

import numpy as np
import pytest

from tools.launch import combat_review as review
from tools.launch.streamer_replay import check_income


def hit(unit=7, **kw):
    return dict(dict(kind="hit", unit=unit, name="charger", source=20, source_name="gun",
                     carrier=30, carrier_name="shot", attack=2, origin=20, origin_name="gun",
                     amount=6, hp_after=0, owner=0, dodged=False, blocked=False,
                     critical=False, burning=False), **kw)


def death(unit=7, **kw):
    return dict(dict(kind="death", unit=unit, name="charger", cleanup=False, owner=0,
                     by_player=True, blow=6, x=40, y=70, source=0, source_name=""), **kw)


def drop(cause, **kw):
    return dict(dict(kind="drop", item=12, value=2, cause=cause, x=40, y=70), **kw)


def pickup(**kw):
    return dict(dict(kind="pickup", item=12, value=2, owner=0), **kw)


def events(*trace):
    return [dict(dict(seq=i, wave=1, frame=20, ms=310), **e) for i,e in enumerate(trace, 1)]


def control(i=0, **kw):
    return dict(dict(wave=1, tick=101+i, sequence=75+i, frame=150*i, next_frame=150*(i+1),
                     accepted_frame=150*i, published_ms=i*2500, next_ms=(i+1)*2500,
                     physics_hz=60, action=0, risk=0, dx=0, dy=0, wallet=10, next_wallet=10), **kw)


def test_overlapping_attacks_and_bounces_join_per_victim():
    shot = dict(kind="projectile", source=20, carrier=30, carrier_name="shot", target=7, attack=2)
    e = review.link(events(
        dict(kind="spawn", unit=7), shot,
        hit(7, hp_after=4, source=22, source_name="turret", carrier=32),
        hit(7), hit(8), hit(9, source=27, source_name="slingshot"),
        death(8), death(7), death(9)))
    assert e[2]["impacts"] == [4, 5]
    assert e[4]["hit_observed_target"] and not e[5]["hit_observed_target"]
    assert e[3]["death"] == 8 and "fatal" not in e[3]
    assert [e[i]["fatal_hit"] for i in (7, 8, 9)] == [5, 4, 6]
    edges = {p["attacker"]: p for p in review.summarize(e, [])["pairs"]}
    assert edges["turret"]["damage_on_killed_targets"] == 6
    assert edges["gun"]["kills"] == 2 and edges["slingshot"]["kills"] == 1


def test_pool_reuse_and_ambiguous_or_blocked_damage():
    e = review.link(events(hit(), death(), dict(kind="spawn", unit=7),
                           hit(dodged=True), hit(blocked=True), death(),
                           hit(), hit(), death(), hit(), death(wave=2)))
    assert e[1]["life"] != e[4]["life"] == 3
    assert all("fatal_hit" not in e[i] for i in (6,9,11))
    assert all("death" not in e[i] for i in (4,5,10))
    totals = review.summarize(e, [])["totals"]
    assert totals["dodged"] == totals["blocked"] == totals["linked_kills"] == 1
    with pytest.raises(ValueError, match="reordered"):
        review.link(events(hit(), death(seq=3)))


def test_cleanup_neutrals_and_hostile_hits_are_separate():
    e = review.link(events(hit(), death(cleanup=True), death(name="res://neutral/tree.tscn"),
                           death(owner=-1, blow=0), death(by_player=False),
                           hit(name="player", source=0, origin=9, origin_name="spitter", owner=-1)))
    assert "death" not in e[1] and all(not e[i]["kill"] for i in range(2,6))
    s = review.summarize(e, review.align(e, [control()]))
    assert s["totals"]["uncredited_deaths"] == 2 and s["totals"]["unowned_zero_blow"] == 1
    assert s["totals"]["incoming"] == 6 and s["movement"][0]["incoming_per_s"] == 6/2.5
    assert any(p["attacker"] == "spitter" and p["target"] == "player" for p in s["pairs"])


def test_material_requires_matching_death_position_frame_value_and_live_id():
    e = review.link(events(death(), drop(0), drop(1, x=39), drop(1, frame=21),
                           drop(1), drop(1), pickup(), pickup(), death(), drop(9),
                           pickup(value=1), death(cleanup=True), drop(12), pickup(wave=2)))
    assert e[1]["drops"] == [5] and e[5]["pickup"] == 7
    assert e[9]["drops"] == [10] and "pickup" not in e[10]
    assert all("death" not in e[i] for i in (2,3,4,6,8,11,13,14))


def test_fatal_hit_after_player_death_and_cleanup(tmp_path):
    lost = death(name="player", by_player=False, owner=-1, source=20, blow=0)
    lethal = hit(name="player", amount=23, source_name="rhino", owner=-1)
    e = review.link(events(dict(kind="player", unit=7), lost, death(9, cleanup=True), lethal))
    path = tmp_path/"damage.jsonl"
    path.write_text(json.dumps(dict(tick=101, wave=1, time=340, frames=[dict(time=298)], lost=6))+"\n")
    review.observed_losses(e, path)
    loss, = review.summarize(e, [])["player_deaths"]
    assert e[4]["death"] == 2 and e[4]["life"] == 1
    assert loss["hit"] == 4 and loss["attacker"] == "rhino"
    assert loss["damage"] == 23 and loss["observed_hp_loss"] == 6
    assert "fatal_hit" not in review.link(events(dict(lost, source=80), lethal))[1]


def test_missing_callback_order_has_independent_candidate_links_only():
    born = dict(kind="spawn", name="charger", unit=7)
    trace = [born, born, hit(), death(), drop(0), pickup(), dict(kind="wallet", owner=0, balance=12)]
    e = review.link(events(*trace))
    assert e[2]["duplicate_of"] == e[3]["life"] == 1
    assert e[5]["candidate_death"] == 4 and e[6]["candidate_drop"] == 5
    assert "death" not in e[5] and "drop" not in e[6]
    s = review.summarize(e, review.align(e, [control(next_wallet=12)]))["totals"]
    assert s["candidate_income"] == s["pickup_income"] == 2
    assert s["verified_drops"] == s["kill_income"] == s["fully_linked_income"] == 0
    assert "candidate_death" not in review.link(events(*trace, death(8)))[5]
    assert "candidate_death" not in review.link(events(*trace, drop(4)))[5]


def test_balance_requires_correct_native_payment_and_observation():
    for wallet, end in [(dict(balance=11, owner=0),11), (dict(balance=12, owner=1),12),
                        (dict(balance=12, owner=0),13), (dict(balance=12, owner=0, frame=21),12)]:
        e = review.link(events(pickup(), dict(kind="wallet", **wallet)))
        s, = review.align(e, [control(next_wallet=end)])
        assert s["net"] == end-10 and not s["pickup_income"]
        assert "credited" not in e[1]


def test_sequence_outranks_clock_ties_and_gaps_remain_unknown():
    e = review.link(events(hit(frame=150, ms=2500), death(frame=150, ms=2500), hit(frame=310, ms=5200)))
    spans = review.align(e, [control(event_seq=0, next_event_seq=0),
                             control(1, event_seq=0, next_event_seq=2, accepted_frame=151, action=2),
                             control(3, event_seq=3, next_event_seq=3, accepted_frame=451)])
    assert e[1]["tick"] == e[2]["tick"] == 102 and "tick" not in e[3]
    assert [s["risk_group"] for s in spans] == ["zero", "transition", "transition"]
    with pytest.raises(ValueError, match="Overlapping"):
        review.align({}, [control(), control()])


def test_risk_rates_use_identical_wave_weights_and_exclude_incomplete_pairs():
    groups = {}
    for w, risk, seconds, rate in [(1, "zero", 15, 2), (1, "positive", 1, 3),
                                   (2, "zero", 3, 6), (2, "positive", 30, 7),
                                   (3, "positive", 99, 100), (1, "transition", 99, 100)]:
        groups[w, "moving", risk] = dict(seconds=seconds, net=rate*seconds,
                                         pickup_income=rate*seconds, incoming=0)
    r, = review.risk_comparison(groups)
    assert r["waves"] == 2 and r["overlap_seconds"] == 4
    assert r["zero"]["net_per_s"] == 5 and r["positive"]["net_per_s"] == 6


def recorded(tmp_path):
    rows = [control(), control(1, dx=6, dy=8, action=1, risk=1.2, next_wallet=15)]
    trace = events(hit(), death(), drop(2), pickup(frame=202, ms=3400),
                   dict(kind="wallet", frame=202, ms=3400, balance=12, owner=0),
                   dict(kind="wallet", frame=204, ms=3450, balance=15, owner=0))
    raw = [[e[k] for k in (review.PREFIX+" "+review.FIELDS[e["kind"]]).split()] for e in trace]
    (tmp_path/"combat-events.jsonl").write_text(json.dumps(raw)+"\n[[7,")
    (tmp_path/"control-timing.jsonl").write_text(json.dumps(
        dict(columns=list(rows[0]), rows=[list(r.values()) for r in rows]))+"\n")
    return review.review(tmp_path, save=True)


def test_delayed_pickup_credited_once_and_linked_back_to_kill(tmp_path):
    result = recorded(tmp_path)
    assert result["last_event"] == 6
    t = result["totals"]
    assert t["fully_linked_income"] == t["kill_income"] == t["pickup_income"] == 2
    assert t["other_net"] == 3 and t["net"] == 5
    moving, stopped = result["movement"]
    assert moving["pickup_per_s"] == .8 and moving["distance"] == 10
    assert moving["risk"] == "positive" and moving["subsequent_income"] == 0
    assert stopped["subsequent_income"] == 2 and stopped["net"] == 0
    assert json.loads((tmp_path/"combat-review.json").read_bytes())["totals"] == t
    assert review.review(tmp_path, wave=1)["totals"] == t
    with pytest.raises(ValueError, match="cannot overwrite"):
        review.review(tmp_path, save=True, wave=1)
    assert dict(review.income_windows(tmp_path,[101,102],5)) == {101:(1,2,3,2)}
    stats = check_income(tmp_path, [101,102], np.ones((2,1)),
                         np.array([[0,0,1,8],[0,0,99,99]]), np.array([4,0]))
    assert stats["windows"] == 1 and stats["observed"] == [1,2,3]
    assert stats["simulated"] == [1,4,4] and stats["mae"] == [0,2,1]
    full = check_income(tmp_path, [101], np.ones((1,1)), np.array([[0,0,1,8]]),
                        np.array([4]), np.array([5]))
    assert full["columns"][-1] == "drop_value" and full["mae"][-1] == 3


@pytest.mark.parametrize("change", [dict(frame=152), dict(continuous=False), dict(wave=2),
                                     dict(physics_hz=59), dict(wallet=9), dict(wallet_checked=False),
                                     dict(payments=0), dict(next_frame=301)])
def test_replay_rejects_unverified_or_incomplete_intervals(tmp_path, change):
    recorded(tmp_path)
    path = tmp_path/"combat-links.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        rows = list(map(json.loads, stream))
    rows[-1].update(change)
    with gzip.open(path, "wt") as stream:
        stream.writelines(json.dumps(r)+"\n" for r in rows)
    assert not list(review.income_windows(tmp_path, [101],5))
