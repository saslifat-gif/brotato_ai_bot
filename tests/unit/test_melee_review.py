"""Delayed reach and post-decision evidence for the recorded melee audit."""

from tools.launch.melee_review import approaches, observed, opportunity, review


def scene():
    target = dict(dx=190., dy=0., vx=0., vy=0., hp=10, radius=22.)
    return dict(wave=3, tick=21, left=20., width=2048., height=1536., x=900., y=800.,
                speed=450., nearby=[target], weapons=[dict(range=135., damage=10, ready=True)],
                warnings=0, nearby_shots=0, incoming=[], nearby_explosions=0)


def trace(action=4):
    return [dict(wave=3, tick=20+i, action=action, sequence=i, frame=i*3,
                 next_frame=(i+1)*3, next_ms=50*(i+1), published_ms=50*i, physics_hz=60,
                 dx=22.5 if action == 4 else -22.5, dy=0.) for i in range(5)]


def test_late_switch_can_move_goal_outside_melee_reach():
    f = scene()
    target, reach, quiet = opportunity(f)
    assert quiet
    ok, linear, disk = approaches(f, target, reach, 4)
    assert ok and 4 in disk and 4 in linear
    assert approaches(f, target, reach, 3) == (False, (), ())
    f["warnings"] = 1
    assert not opportunity(f)[2]
    f["weapons"][0]["ready"] = False
    assert opportunity(f)[1] == 0


def test_an_extra_body_can_block_the_only_approach():
    f = scene()
    f["nearby"].append(dict(f["nearby"][0], dx=50., vx=-300., hp=130))
    ok, linear, disk = approaches(f, f["nearby"][0], 135, 4)
    assert ok and not linear and not disk
    assert opportunity(f) is None


def test_recorded_displacement_requires_adjacent_acknowledgements():
    f, rows = scene(), trace()
    totals = review([f], rows)
    assert totals["matched"] == totals["matched_reached"] == 1
    rows[2]["sequence"] += 2
    assert observed(rows, 1, f["nearby"][0], 135, (4,), 9) is None
    assert review([f], rows)["matched_incomplete"] == 1
    rows[0]["next_ms"] += 16
    assert review([f], rows)["traced"] == 0
