from itertools import accumulate

import pytest

from brotato_ai.domain.streamer import permits_search, permits_spend
from tools.launch.streamer_review import credit, replay


def row(i, start, frames, balance, gain=0, dx=0.):
    return dict(wave=6, sequence=i, physics_hz=60, frame=start, next_frame=start+frames,
                published_ms=start*17, next_ms=(start+frames)*17,
                dx=dx, dy=0., wallet=balance, next_wallet=balance+gain)


def test_income_thresholds():
    assert [credit(x) for x in (0, 33, 66, 67, 99, 100, 833, 834, 2000)] == [1,1,1,2,2,3,24,25,25]
    cash = list(accumulate(range(131), lambda m, _: m + credit(m), initial=30))
    assert cash[-2] < 834 <= cash[-1] == 851


@pytest.mark.parametrize("incoming", [True, False])
def test_turret_can_return_to_the_cap_in_one_credit(incoming):
    args = dict(incoming=incoming, structure=True, rescues=False)
    assert permits_spend(1069, 816, **args)
    assert permits_spend(1069, 810, **args)
    assert not permits_spend(1069, 809, **args)
    assert not permits_spend(1069, 816, **dict(args, structure=False))


def test_search_leaves_room_for_a_fresh_turret_and_cannot_reset():
    assert not permits_search(135, 135, 5, 5, 0)
    assert permits_search(226, 226, 6, 6, 0)
    assert not permits_search(226, 220, 8, 6, 1)
    assert permits_search(355, 348, 9, 7, 1)
    assert not permits_search(355, 339, 1, 7, 2)
    assert not permits_search(834, 834, 9, 8, 0)
    assert not permits_search(520, 520, 12, 11, 0)


def test_interest_compounds_and_pickups_are_kept_separate():
    # Two receipts over one second of rest are still only one opportunity.
    q = replay([row(1, 0, 59, 65, 1), row(2, 59, 2, 66, 1),
                row(3, 61, 59, 67, 3)], extra=32)
    assert (q["matches"], q["estimate"], q["marginal"]) == (2, 3, 2)
    assert q["longest_s"] == 2 and q["still_pct"] == 100


def test_spawn_delay_corrects_clock_but_does_not_extend_observed_rest():
    data = [row(1, 150, 53, 455, 13), row(2, 203, 60, 468, 14)]
    opening = dict(wave=6, physics_frame=150, wave_length=60, wave_left=59.853)
    observed = replay(data, opening=opening, tolerance=.05)
    assert observed["estimate"] == 27 and observed["longest_s"] == 1.88
    assert replay(data)["matches"] == 0
    assert replay(data, opening=dict(opening, wave_left=58.85))["matches"] == 0


def test_breaks_gaps_and_exit_frames():
    q = [row(1, 0, 32, 201), row(2, 32, 2, 201, dx=9.),
         row(3, 34, 30, 201, 6), row(5, 68, 30, 207, 6)]
    assert replay(q)["matches"] == 0 and replay(q)["gaps"] == 1
    last = [row(1, 0, 59, 100), row(2, 59, 3, 100, 3, dx=8.)]
    assert replay(last)["estimate"] == 3
    assert replay(last, boundary=False)["estimate"] == 0
    with pytest.raises(ValueError):
        replay([dict(last[0], next_wallet=None)])
    with pytest.raises(ValueError):
        replay([last[0], dict(last[1], wave=7)])

