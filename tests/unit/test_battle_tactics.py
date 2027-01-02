from copy import deepcopy

import numpy as np
import pytest

from brotato_ai.control.battle_tactics import (
    approach_style, attack_reach, expected_passes, ready_by, tactical_move, through_target,
)
from brotato_ai.control.trajectory import Orbit, avoid_contact, approach_fruit, indirect_attacks
from brotato_ai.domain.decisions import HazardRisk


def target(dx, dy=0, **extra):
    return dict(position=dict(x=1000+dx, y=750+dy), velocity=dict(x=0, y=0),
                radius=18, **extra)


def arena(char="hunter", hp=70, reach=420):
    weapon = dict(id="weapon_crossbow", damage=25, crit_chance=.75, range=reach,
                  ready=True, cooldown_frames=40, cooldown_remaining=0)
    return dict(phase="combat", player=target(0, health=hp, max_health=70),
                wave=dict(number=9, time_left=35., duration=60), arena=dict(width=2048,height=1536),
                combat=dict(move_speed=450, character_id="character_"+char, weapons=[weapon],
                            weapon_range=reach, ranged_count=1),
                enemies=[target(180), target(270), target(330)], projectiles=[])


def move(s, original=1, *, risks=None, routes=None, previous=None, collecting=False):
    risks = risks or [HazardRisk()] * 9
    return tactical_move(s, risks, original, np.zeros(9), routes, previous, lag=.02, collecting=collecting)


def test_hunter_aligns_crit_pierce_while_lich_keeps_the_existing_shot():
    s = arena()
    assert move(s) == (3, "pierce")
    orbit = Orbit()
    assert avoid_contact(s, [HazardRisk()]*9, 1, orbit=orbit) == 3
    assert orbit.tactic == "pierce"
    s["combat"]["character_id"] = "character_lich"
    assert move(s) is None
    avoid_contact(s, [HazardRisk()]*9, 1, orbit=orbit)
    assert orbit.tactic == ""


def test_masochist_axe_seeks_a_finish_while_scissors_keep_their_own_style():
    s = arena("masochist", reach=190)
    s["combat"].update(ranged_count=0, melee_count=1)
    s["combat"]["weapons"][0].update(id="weapon_ghost_axe")
    for enemy in s["enemies"]:
        enemy["health"] = 18
    step = move(s, original=3)
    assert step and step[1] == "reap"
    assert move(s, original=3, routes=np.full((9,9), 2.)) is None
    s["combat"]["weapons"][0].update(id="weapon_scissors")
    assert approach_style(s["combat"], s["wave"]) == "retaliate"


def test_artificer_lines_up_shredder_pierces_within_blast_range():
    s = arena("artificer")
    s["combat"]["hud_stats"] = dict(elemental_damage=15)
    s["combat"]["weapons"][0].update(id="weapon_shredder", piercing=3)
    assert move(s) == (3, "blast")
    s["combat"]["weapons"][0].update(id="weapon_nuclear_launcher", piercing=0)
    assert move(s) is None


def test_nearby_buffer_only_breaks_a_tie_with_damage_and_two_moving_exits():
    s = arena("jack")
    s["wave"]["number"] = 16
    s["enemies"] = [target(-180, id="buffer", health=22), target(180, id="baby_alien")]
    routes = np.zeros((9, 9))
    def preferred():
        out = move(s, routes=routes)
        return out and out[1] == "buffer_shot"
    assert preferred()
    assert move(s, routes=routes, collecting=True) is None
    s["enemies"][0]["health"] = 26
    assert not preferred()
    s["enemies"][0]["health"] = 22
    s["player"]["health"] = 54
    assert not preferred()
    s["player"]["health"] = 70
    s["attack_indicators"] = [dict(shape="circle")]
    assert not preferred()
    s["attack_indicators"] = []
    routes[:, 2:] = 1.
    assert not preferred()
    routes[:, 2:] = 0.
    s["wave"]["time_left"] = 2.
    assert not preferred()


def test_buffer_bonus_cannot_move_into_a_costlier_lane_or_replace_guide_mechanics():
    s = arena("jack")
    s["wave"]["number"] = 16
    s["enemies"] = [target(-180, id="buffer", health=22), target(180, id="baby_alien")]
    routes, costs = np.zeros((9, 9)), np.full(9, .05)
    costs[1] = 0.
    result = tactical_move(s, [HazardRisk()]*9, 1, costs, routes, None, lag=.02)
    assert not result or result[1] != "buffer_shot"
    for char in ("pacifist", "lich", "soldier", "masochist", "bull", "streamer", "golem", "vampire"):
        s["combat"]["character_id"] = "character_" + char
        result = move(s, routes=routes)
        assert not result or result[1] != "buffer_shot"


@pytest.mark.usefixtures("reference_risk")
def test_lich_seeks_heal_on_hit_only_with_firing_window_and_room():
    s = arena("lich", hp=39, reach=300)
    s["enemies"] = [target(335)]
    assert move(s, 3) == (4, "heal_hit")
    s["combat"]["weapons"][0].update(ready=False, cooldown_remaining=.8)
    assert move(s, 3) is None
    s["combat"]["weapons"][0].update(ready=True)
    s["player"]["health"] = 28
    assert move(s, 3) is None


def test_timer_seconds_and_native_equipment_frames_are_distinct():
    weapon = dict(cooldown_frames=50, cooldown_duration=50, cooldown_remaining=9)
    assert ready_by(weapon, .17) and not ready_by(weapon, .14)
    assert not ready_by(dict(weapon, cooldown_remaining=37), .17)
    assert not ready_by(dict(weapon, cooldown_seconds=.72), .17)
    assert not ready_by(dict(weapon, is_reloading=True, ready=True), .17)
    assert weapon["cooldown_remaining"] == 9


def test_cyborg_changes_objective_at_half_wave():
    s = arena("cyborg")
    assert approach_style(s["combat"], s["wave"]) == "minigun"
    assert approach_style(s["combat"], {}) == "minigun"
    s["turrets"] = [dict(x=890, y=635)]
    assert not indirect_attacks(s)
    s["wave"]["time_left"] = 30
    assert approach_style(s["combat"], s["wave"]) == "turrets"
    assert indirect_attacks(s)
    s["turrets"] = []
    assert not indirect_attacks(s)


def test_mixed_range_follows_the_weapons_contributing_the_damage():
    gun = dict(id="weapon_minigun", range=400, cooldown_frames=3, damage=19)
    wrench = dict(id="weapon_wrench", range=175, cooldown_frames=67, damage=12)
    combat = dict(ranged_count=1, weapon_range=175, weapons=[gun, wrench, wrench])
    assert attack_reach(combat, 350) == 400
    assert combat["weapon_range"] == 175
    gun["damage"] = 1
    assert attack_reach(combat, 350) == 175
    assert attack_reach(dict(weapons=[dict(range=99)], ranged_count=1), 200) == 200


def test_cryptid_protects_a_live_tree_between_packs_if_a_swing_will_be_ready():
    s = arena("cryptid", reach=175)
    s["combat"].update(ranged_count=0, melee_count=1)
    s["enemies"] = []
    s["trees"] = [dict(x=1240, y=750)]
    w = s["combat"]["weapons"][0]
    w.update(id="weapon_stick", ready=False, cooldown_seconds=.24)
    turn, tactic = move(s, 4, previous=4)
    assert turn in (1, 2) and tactic == "trees"
    assert move(s, 3) is None
    w.update(cooldown_seconds=.65)
    assert move(s, 4) is None
    w.update(ready=True)
    risks = [HazardRisk(projectile=.25)]*9
    risks[4] = HazardRisk()
    assert move(s, 4, risks=risks) is None
    s["trees"] = []
    assert move(s, 4) is None


def test_cryptid_wont_switch_to_a_sweep_that_would_break_a_tree():
    s = arena("cryptid", reach=175)
    s["combat"].update(ranged_count=0, melee_count=1)
    s["combat"]["weapons"][0].update(id="weapon_stick")
    assert move(s, 3)[1] == "sweep"
    s["trees"] = [dict(x=1170, y=750)]
    assert move(s, 3) is None


def test_turret_cover_is_worth_a_clear_turn_but_no_projectile_risk():
    s = arena("cyborg")
    s["wave"]["time_left"] = 20
    s["enemies"] = [target(0, 540)]
    s["turrets"] = [dict(x=1315, y=740), dict(x=1320, y=765)]
    assert move(s, 3) == (4, "turrets")
    turn = move(s, 3, previous=3)
    assert not turn or turn[0] in (1, 2, 5, 7)
    danger = [HazardRisk(projectile=.2)]*9
    danger[3] = HazardRisk()
    assert move(s, 3, risks=danger) is None
    s["turrets"] = []
    assert move(s, 3) != (4, "turrets")


def test_golem_surfs_shield_range_at_half_hp_brawler_closes_the_gap():
    s = arena("golem", hp=35, reach=175)
    s["combat"].update(melee_count=1, ranged_count=0)
    s["combat"]["weapons"][0].update(id="weapon_spiky_shield")
    s["enemies"] = [target(140)]
    assert move(s, 3) == (1, "shield_kite")
    s["player"]["health"] = 15
    assert move(s, 3) is None
    s["player"]["health"] = 70
    s["enemies"] = [target(256)]
    assert move(s, 3) is None
    s["combat"].update(character_id="character_brawler")
    s["combat"]["weapons"][0].update(id="weapon_claw")
    assert move(s, 3) == (4, "combo")


@pytest.mark.parametrize("guard", ["warning", "projectile", "wall", "single_exit", "low_health", "reverse"])
@pytest.mark.usefixtures("reference_risk")
def test_closed_firing_line_leaves_emergency_direction_intact(guard):
    s = arena()
    risks = [HazardRisk()] * 9
    routes = np.zeros((9,9))
    if guard=="warning":
        s["attack_indicators"] = [dict(radius=100)]
    if guard=="projectile":
        risks = [HazardRisk(projectile=.2) for i in range(9)]
        risks[1] = HazardRisk()
    if guard=="wall":
        risks = [HazardRisk(boundary=.2)]*9
    if guard=="single_exit":
        routes[:,1:] = 5.
    if guard=="low_health":
        s["player"]["health"] = 20
    result = move(s, risks=risks, routes=routes, previous=4 if guard=="reverse" else None)
    assert not result or (guard=="reverse" and result[0] not in (3,5,7))


@pytest.mark.usefixtures("reference_risk")
def test_elite_finish_requires_health_time_a_clear_lane_and_reachable_target():
    s = arena("jack")
    s["combat"]["weapons"][0].update(id="weapon_laser_gun", crit_chance=0, piercing=0)
    s["enemies"] = [target(440, is_elite=True, health=130, max_health=650)]
    action, tactic = move(s, 3)
    assert tactic == "finish_elite" and action in (4, 6, 8)
    early = deepcopy(s)
    early["enemies"][0]["health"] = 510
    assert move(early, 3)[1] == "focus_elite"
    early["wave"]["time_left"] = 9.
    assert move(early, 3) is None
    for change in [dict(is_attacking=True), dict(velocity=dict(x=-680,y=0))]:
        updated = deepcopy(s)
        updated["enemies"][0].update(change)
        assert move(updated, 3) is None
    s["wave"]["time_left"] = 1.
    assert move(s, 3) is None
    s["wave"]["time_left"] = 30.
    s["enemies"].append(target(240))
    assert move(s, 3) is None
    s["enemies"].pop()
    s["player"]["health"] = 49
    assert move(s, 3) is None


def test_pierce_only_counts_if_the_shot_can_reach_the_elite():
    def hits(bodies, weapon):
        offsets = np.tile(np.array(bodies, dtype=float), (9, 1, 1))
        distances = np.linalg.norm(offsets, axis=2)
        return through_target(offsets, distances, distances.argmin(axis=1),
                              len(bodies) - 1, 38, [weapon])
    piercing = dict(id="weapon_laser_gun", range=420, piercing=1)
    crit = dict(id="weapon_crossbow", range=420, piercing=0, crit_chance=.7)
    assert np.allclose(hits([(200, 0), (360, 0)], piercing), 1)
    assert np.allclose(hits([(200, 0), (360, 0)], crit), .7)
    higher = dict(crit, crit_piercing=2)
    assert np.allclose(hits([(200, 0), (270, 0), (360, 0)], higher), .7)
    assert not hits([(130, 0), (200, 0), (270, 0), (360, 0)], higher).any()
    final = dict(crit, crit_piercing=4, crit_chance=1.0625)
    assert np.allclose(expected_passes(np.array([0, 1, 2, 5]), [crit, final]), [0., .85, 1.35, 2.35])
    for blocked in [[(200, 0), (270, 0), (360, 0)], [(200, 0), (360, 80)],
                    [(200, 0), (440, 0)]]:
        assert not hits(blocked, piercing).any()
        assert not hits(blocked, crit).any()


def test_glutton_accounts_for_nearby_pack_but_vampire_cannot_heal_from_fruit():
    s = arena("glutton")
    s["pickups"] = [target(-150, category="healing"), target(225, category="healing")]
    risks = [HazardRisk()]*9
    assert approach_fruit(s, risks, None) == 4
    assert approach_fruit(s, risks, np.array([0,0,0,0,1,0,1,0,1])) == 3
    s["combat"]["character_id"] = "character_vampire"
    s["player"]["health"] = 20
    assert approach_fruit(s, risks, None) is None


@pytest.mark.parametrize("char,gear,melee,expected", [
    ("arms_dealer", ["wrench", "taser"], 1, "turrets"),
    ("arms_dealer", ["knife", "ghost_scepter"], 1, "mixed"),
    ("arms_dealer", ["ghost_scepter"], 0, "kite"),
    ("king", ["pistol"], 0, "pistols"),
    ("vagabond", ["plank", "fireball"], 1, "blast"),
    ("baby", ["stick"]*14, 14, "sticks"),
    ("hunter", ["sniper_gun"]*3, 0, "snipe"),
    ("vampire", ["spiky_shield"]*6, 6, "fangs"),
    ("jack", ["icicle"]*6, 0, "isolate"),
])
def test_guide_style_uses_equipped_weapons_in_this_wave(char,gear,melee,expected):
    c = dict(character_id="character_"+char, melee_count=melee, ranged_count=len(gear)-melee,
             weapons=[dict(id="weapon_"+w) for w in gear])
    assert approach_style(c, dict(number=10)) == expected


@pytest.mark.usefixtures("reference_risk")
def test_wounded_vampire_skims_a_pack_only_with_reserve_and_two_moving_exits():
    s = arena("vampire", hp=33, reach=155)
    shield = dict(s["combat"]["weapons"][0], id="weapon_spiky_shield")
    s["combat"].update(weapons=[shield]*6, ranged_count=0, melee_count=6,
                       hud_stats=dict(armor=15, lifesteal=18))
    s["enemies"] = [target(192, y, contact_damage=14) for y in (-32, 0, 32)]
    s["enemies"] += [target(-500, 5*i, contact_damage=32) for i in range(43)]
    routes = np.zeros((9, 9))
    assert move(s, routes=routes) == (4, "fangs")
    assert move(s) is None
    s["player"]["health"] = 32
    assert move(s, routes=routes) is None
    s["player"]["health"] = 33
    routes[:, 2:] = .7
    assert move(s, routes=routes) is None
    routes[:] = 0
    s["combat"]["hud_stats"]["lifesteal"] = 0
    assert move(s, routes=routes) is None
    s["combat"]["hud_stats"]["lifesteal"] = 18
    s["enemies"][0].pop("contact_damage")
    assert move(s, routes=routes) is None


def test_long_reach_boss_approach_keeps_distance_at_500_instead_of_closing():
    from brotato_ai.control.trajectory import firing_lane
    boss = target(500, is_boss=True)
    s = arena("hunter", reach=785)
    assert firing_lane(s,[boss],(1000,750),1)[0] < 0
    s["combat"]["character_id"] = "character_ranger"
    assert firing_lane(s,[boss],(1000,750),1)[0] > 0



def test_live_lich_takes_the_lower_health_trade_only_when_ready():
    s = arena("lich", hp=28, reach=300)
    s["enemies"] = [target(335)]
    assert move(s, 3) == (4, "heal_hit")
    s["combat"]["weapons"][0].update(ready=False, cooldown_remaining=.8)
    assert move(s, 3) is None
