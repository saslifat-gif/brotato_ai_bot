"""Count visible Pursuers and distinguish observations from population totals."""
import pytest

from tools.launch.bull_review import review


def frame(left, *hp, wave=17):
    return dict(wave=wave, left=left, speed=517,
                stats=dict(melee_damage=48),
                nearby=[dict(id="pursuer", runtime_id=i, hp=v, vx=518, vy=0)
                        for i, v in enumerate(hp)])


def test_deduplicate_enhanced_enemies_without_bridging_absence():
    r = review(iter([frame(58, 552, 1379), frame(57, 378, 1205),
                     frame(56, 204), frame(55, 30, 335), frame(52, 10)]))
    assert r["distinct"] == 2 and r["above_ordinary"] == 1
    assert r["blast"] == 174 and r["ordinary_steps"] == 4 and r["highest_steps"] == 8
    assert r["common_drops"] == [(174, 4)]
    assert r["faster"] == r["readings"] == 8


def test_single_sample_empty_and_mixed_waves():
    assert review([frame(60)])["highest_steps"] is None
    with pytest.raises(ValueError):
        review([frame(60), frame(59, wave=19)])
    with pytest.raises(ValueError):
        review([])
