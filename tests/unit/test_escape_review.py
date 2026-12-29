"""Short delayed direction checks also cover contact at the room boundary."""
from tools.launch.escape_review import assess, review, summarize


def example(x=24., y=1524., prior=0, target=(500., 500.), velocity=(0., 0.)):
    def point(a, b):
        return dict(x=a, y=b)
    actor = dict(id="alien", position=point(*target), velocity=point(*velocity), radius=16)
    frame = dict(tick=9, action=6, player=dict(position=point(x, y), radius=21),
                 enemies=[actor], projectiles=[], warnings=[])
    return dict(arena=dict(width=2048., height=1536.), wave=9, speed=480.,
                frames=[dict(action=prior, tick=8), frame])


def test_corner_clips_immobile_headings_and_duplicate_hit_traces():
    e = example()
    assert assess(e, 0) is None
    result, = review([e, e])
    assert result["corner"] and result["mobile"] == 3
    assert result["linear"] == result["disk"] == result["pursuit"] == [1, 4, 6]
    assert not result["overlap"]
    assert summarize([result])["disk_other"] == 0
    assert assess(example(x=500., y=1000.), 1)["mobile"] == 8


def test_corner_clearance_checks_coast_and_includes_overlap():
    e = example(x=100., y=100., prior=3, target=(50., 100.))
    assert assess(e, 1, delays=(0,))["linear"]
    assert not assess(e, 1)["linear"]
    hit = assess(example(target=(24., 1500.)), 1)
    assert hit["overlap"] and not hit["pursuit"]


def test_expanding_disk_can_rule_out_clear_constant_velocity():
    e = example(x=600., y=600., target=(645., 600.), velocity=(800., 0.))
    row = assess(e, 1)
    assert len(row["linear"]) == 8
    assert not row["disk"]
    assert not assess(example(y=1535.), 1)
