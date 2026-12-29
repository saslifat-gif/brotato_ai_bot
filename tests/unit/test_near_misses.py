from collections import deque
from copy import deepcopy

import pytest

from brotato_ai.control.near_misses import measured_pass
from tools.launch.game_agent import evasion_note


def sample(projectile=True):
    frames = []
    for i in range(7):
        # Without the change of direction, the shot would intersect
        # the old centre on the fifth frame.
        obj = dict(id="bullet" if projectile else "charger", runtime_id=99,
                   position=dict(x=820+i*45,y=640), velocity=dict(x=1080,y=0),
                   radius=14, hostile=True, is_charging=True, is_attacking=True)
        s = dict(phase="combat", published_at_ms=1100+i*42, tick=20+i,
                 wave=dict(number=4, time_left=12.5-.042*i),
                 player=dict(position=dict(x=1000, y=640+14*i),
                             health=18, max_health=20, radius=21, velocity=dict(x=0, y=0)),
                 combat=dict(character_id="character_soldier"),
                 enemies=[] if projectile else [obj], projectiles=[obj] if projectile else [])
        frames.append(s)
    return [(s, 2) for s in frames[:-1]], frames[-1]


@pytest.mark.parametrize("bullet", [True, False])
def test_receding_pass_credits_one_movement_only(bullet):
    previous, end = sample(bullet)
    seen = deque(maxlen=128)
    untouched = deepcopy(previous)
    event = measured_pass(previous, end, seen)
    assert event["kind"] == ("projectile" if bullet else "charge")
    assert 8 < event["clearance"] < 22
    assert not measured_pass(previous, end, seen)
    assert untouched == previous
    s = dict(close_pass=event, wave=4, wave_left=11, hp=18)
    assert ("子弹" if bullet else "冲锋") in evasion_note(s)
    assert not evasion_note(dict(s, wave_left=7))
    assert not evasion_note(dict(s, hp=16))
    assert not evasion_note(dict(s, wave=5))


@pytest.mark.parametrize("bad", ["wrong_id", "hidden", "contact", "random_dodge", "hit", "gap", "other_wave",
                                 "other_character", "continued", "friendly", "unknown_hitbox"])
def test_no_claim_after_an_unobserved_or_unnecessary_evasion(bad):
    previous, end = sample()
    if bad == "wrong_id": end["projectiles"][0]["runtime_id"] = 41
    if bad == "hidden": previous[2][0]["projectiles"].clear()
    if bad == "contact": previous[2][0]["contacts"] = [{"id": "enemy_projectile"}]
    if bad == "random_dodge": previous[4][0]["player"]["position"]["y"] = 650
    if bad == "hit": previous[4][0]["player"]["health"] = 16
    if bad == "gap": previous[2][0]["published_at_ms"] += 201
    if bad == "other_wave": end["wave"]["number"] = 5
    if bad == "other_character": end["combat"]["character_id"] = "character_bull"
    if bad == "continued": previous[0][0]["player"]["velocity"]["y"] = 333
    if bad == "friendly": end["projectiles"][0]["hostile"] = False
    if bad == "unknown_hitbox": del end["projectiles"][0]["radius"]
    assert measured_pass(previous, end, []) is None

