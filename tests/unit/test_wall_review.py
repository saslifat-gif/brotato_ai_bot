import pytest

from tools.launch.wall_review import review


def interval(tick, dx=0):
    return dict(wave=1, tick=tick, frame=tick*3, next_frame=tick*3+3,
                next_ms=tick+1, published_ms=tick, sequence=tick,
                physics_hz=60, action=4, dx=dx, dy=0.)


def anchor(x):
    return dict(x=x, y=500, width=2048, height=1536)


def test_gaps_break_wall_stays_and_requests_use_original_direction():
    rows = [interval(1), interval(2), interval(4), interval(5)]
    stats = review(rows, {(1, 1): anchor(24), (1, 5): anchor(24)},
                   {(1, 1): (3, 4), (1, 2): (4, 4)})
    assert stats["tracked_s"] == stats["edge_s"] == .15
    assert stats["observed_s"] == .2
    assert stats["longest_s"] == .1
    assert stats["outward"] == stats["inward"] == stats["unmatched"] == 1


def test_refuse_inconsistent_displacements():
    with pytest.raises(ValueError, match="Displacement mismatch"):
        review([interval(1, 20), interval(2)], {(1, 1): anchor(24), (1, 2): anchor(24)}, {})


def test_corner_is_distinct_from_edge_and_stops_at_gap():
    rows = [interval(1, 50), interval(2), interval(4)]
    anchors = {(1, 1): dict(anchor(124), y=100), (1, 4): dict(anchor(2024), y=1524)}
    stats = review(rows, anchors, {})
    assert stats["corner_s"] == .1
    assert stats["longest_corner_s"] == stats["edge_s"] == .05
