"""Only direct attackers trade defensive upgrades for damage and sidesteps."""
from collections import Counter
from copy import deepcopy

import pytest

from brotato_ai.control.attack_movement import crossing, edge_material, volley_target, warning_shot
from brotato_ai.control.trajectory import Orbit, avoid_contact
from brotato_ai.domain.decisions import HazardRisk
from brotato_ai.ui.build_guides import GUIDES, guide_for, record
from brotato_ai.ui.loadout_math import effect_id, evaluate, marginal_stats
from brotato_ai.ui.offense import attack_gain, attack_priority
from brotato_ai.ui.roster import RosterBuild


def test_hunter_190433_can_turn_back_before_the_projected_wall():
    import numpy as np
    state = dict(wave=dict(number=3, time_left=2.63),
                 player=dict(health=8, max_health=8, position=dict(x=252, y=768)),
                 combat=dict(character_id="character_hunter", move_speed=450),
                 enemies=[dict(position=dict(x=850, y=768), velocity=dict(x=-232, y=0))],
                 pickups=[dict(category="material", position=dict(x=63, y=728), material_value=1),
                          dict(category="material", position=dict(x=43, y=624), material_value=2)])
    risks = [HazardRisk()]*9
    risks[3] = HazardRisk(boundary=2.6)
    routes = np.zeros((9, 9))
    def choose(blocked=()):
        return edge_material(state, risks, routes, blocked, .02, 0., 450.)
    assert choose() == 3
    orbit = Orbit()
    assert avoid_contact(state, risks, 2, 2, orbit) == 3
    assert orbit.tactic == "edge_material"
    assert choose((3,)) is None
    assert choose((4, 6)) is None
    routes[3, [4, 6]] = 1.
    assert choose() is None
    routes.fill(0)
    state["projectiles"] = [dict(hostile=True)]
    assert choose() is None
    state["projectiles"].clear()
    state["enemies"][0]["position"]["x"] = 465
    assert choose() is None
    state["enemies"].clear()
    state["player"]["position"]["x"] = 105
    assert choose() is None
    state["player"]["position"] = dict(x=252, y=210)
    assert choose() is None
    state["player"]["position"] = dict(x=252, y=768)
    state["player"]["health"] = 7
    assert choose() is None
    state["player"]["health"] = 8
    state["wave"]["number"] = 11
    assert choose() is None


def crossing_scene():
    return dict(wave=dict(number=7, time_left=20),
                player=dict(health=20, max_health=20, position=dict(x=950, y=700)),
                combat=dict(character_id="character_soldier", weapons=[dict(range=400, ready=True)],
                            ranged_count=1, weapon_range=400, move_speed=450),
                enemies=[dict(position=dict(x=950, y=1030), radius=16)],
                projectiles=[dict(position=dict(x=720, y=700), velocity=dict(x=910, y=0),
                                  radius=12, hostile=True)])


def test_soldier_steps_to_the_firing_side_then_stops_to_fire():
    scene = crossing_scene()
    old, orbit = deepcopy(scene), Orbit()
    risks = [HazardRisk()]*9
    assert avoid_contact(scene, risks, 4, 0, orbit) == 2
    assert orbit.tactic == "shot_step" and old == scene
    scene["projectiles"].clear()
    assert avoid_contact(scene, risks, 4, 2, orbit) == 0
    assert orbit.tactic == "burst"


def pursuit_scene():
    scene = crossing_scene()
    scene["projectiles"] = []
    scene["combat"].update(move_speed=544, ranged_count=6, weapons=[
        dict(id="weapon_revolver", range=519, ready=True, damage=d)
        for d in (59, 59, 59, 97, 97, 97)])
    scene["player"].update(health=31, max_health=31, radius=21)
    scene["enemies"] = [dict(id="pursuer", health=9, radius=26, contact_damage=18,
                             position=dict(x=1085, y=700), velocity=dict(x=-560, y=0))]
    return scene


def test_soldier_fires_during_distant_slash_only_with_two_clear_exits():
    scene, orbit = pursuit_scene(), Orbit()
    scene["enemies"][0]["position"]["x"] += 210
    w = dict(type="slash_warning", shape="rectangle", time_to_activate=.12, duration=.12,
             slash_frames=[[.12, 900, 1150, 60, 14], [.18, 920, 1060, 130, 14],
                           [.24, 1020, 1020, 25, 14]])
    scene["attack_indicators"] = [w]
    risks, routes = [HazardRisk()]*9, [0., .3, .4] + [4.]*6
    def check():
        return warning_shot(scene, risks, routes, (), .026, -544., 0.)
    old = deepcopy(scene)
    assert check()
    assert avoid_contact(scene, risks, 3, 3, orbit) == 0
    assert orbit.tactic == "slash_shot" and scene == old
    routes[2] = 3.
    assert not check()
    routes[2] = .4
    risks[1] = HazardRisk(indicator=.1)
    assert not check()
    risks[1] = HazardRisk()
    scene["attack_indicators"].append(dict(shape="circle"))
    assert not check()
    scene["attack_indicators"].pop()
    # A swept box crosses the stop between keys even though the two
    # endpoints alone are far away.
    w["slash_frames"] = [[.12, 900, 560, 120, 14], [.24, 950, 880, 120, 14]]
    assert not check()
    avoid_contact(scene, risks, 3, 3, orbit)
    assert orbit.tactic != "slash_shot"


def test_soldier_shoots_only_between_clear_moving_pillars():
    scene, orbit = pursuit_scene(), Orbit()
    scene["enemies"][0]["position"]["x"] += 210
    warnings = [dict(type="circle_warning", shape="circle", time_to_activate=.12,
                     id="res://projectiles/pillar_enemy/pillar_projectile.tscn",
                     duration=.14, radius=23, velocity=dict(x=375., y=0.),
                     position=dict(x=500+i*42, y=1190)) for i in range(20)]
    scene["attack_indicators"] = warnings
    risks = [HazardRisk()]*9
    old = deepcopy(scene)
    assert avoid_contact(scene, risks, 3, 3, orbit) == 0
    assert orbit.tactic == "pillar_shot" and scene == old
    def check():
        return warning_shot(scene, risks, [0., .3, .4]+[4.]*6, (), .026, -544., 0.)
    assert check() == "pillar_shot"
    # Only the downward exit is swept. Reject the volley with just one way out.
    warnings[-1].update(position=dict(x=858, y=820))
    assert not check()
    warnings[-1].update(position=dict(x=858, y=700), active=True, time_to_activate=0.)
    assert not check()
    warnings[-1] = dict(warnings[0], id="unknown")
    assert not check()
    warnings[-1] = dict(warnings[0], time_to_activate=.5)
    assert not check()
    warnings[-1] = warnings[0]
    scene["enemies"][0]["position"]["x"] -= 210
    avoid_contact(scene, risks, 3, 3, orbit)
    assert orbit.tactic != "pillar_shot"


def test_soldier_rejects_slash_while_reloading_or_still_moving_into_it():
    scene = pursuit_scene()
    scene["attack_indicators"] = [dict(type="slash_warning", duration=.12, time_to_activate=0.,
        slash_frames=[[0., 862, 700, 10, 10], [.12, 862, 700, 10, 10]])]
    def check(vx):
        return warning_shot(scene, [HazardRisk()]*9, [0.]*9, (), .04, vx, 0.)
    assert check(0.)
    assert not check(-544.)
    for gun in scene["combat"]["weapons"]:
        gun["is_reloading"] = True
    assert not check(0.)


def test_soldier_pulses_revolvers_before_a_faster_pursuer_closes():
    scene, orbit = pursuit_scene(), Orbit()
    old = deepcopy(scene)
    assert avoid_contact(scene, [HazardRisk()]*9, 3, 3, orbit) == 0
    assert orbit.tactic == "stop_volley" and old == scene
    for action, blocked in [(3, {0}), (0, ())]:
        avoid_contact(scene, [HazardRisk()]*9, 3, action, orbit, blocked=blocked)
        assert orbit.tactic != "stop_volley"


def test_volley_reserves_a_miss_and_never_drops_secondary_threats():
    import numpy as np
    scene = pursuit_scene()
    target = scene["enemies"][0]
    risks = [HazardRisk()]*9
    def check():
        return volley_target(scene, risks, np.zeros(9), .026, -544, 0)
    assert check() is target
    for gun in scene["combat"]["weapons"]:
        gun.update(id="weapon_double_barrel_shotgun_3", nb_projectiles=5)
    assert check() is target
    target.update(health=372)
    assert check() is None
    target.update(health=80)
    scene["enemies"].append(dict(target, position=dict(x=930, y=580)))
    assert check() is None
    scene["enemies"].pop()
    risks[0] = HazardRisk(projectile_path=.05)
    assert check() is None
    risks[0] = HazardRisk()
    scene["attack_indicators"] = [dict(shape="circle")]
    assert check() is None
    scene["attack_indicators"].clear()
    for w in scene["combat"]["weapons"][1:]:
        w["ready"] = False
    assert check() is None


def test_volley_shortens_the_window_only_when_outpaced_and_healthy():
    import numpy as np
    scene = pursuit_scene()
    target = scene["enemies"][0]
    target["position"]["x"] = 1037
    def check(cost):
        return volley_target(scene, [HazardRisk()]*9, np.full(9, cost), .026, -544, 0)
    assert check(1.5) is None
    assert check(2.5) is target
    assert check(32) is target
    scene["player"]["health"] = 16
    assert check(32) is None


def test_incoming_and_receding_shots_and_dash_identification():
    s = crossing_scene()
    shot = s["projectiles"][0]
    assert crossing(s, (0, 0), None, .026)[2]
    shot["velocity"]["x"] = -910
    assert crossing(s, (0, 0), None, .026) is None
    shot.update(velocity=dict(x=910, y=0), hostile=False)
    assert crossing(s, (0, 0), None, .026) is None
    s["enemies"].append(dict(shot, is_charging=True))
    assert crossing(s, (0, 0), None, .026) is None
    s["enemies"][1]["id"] = "horned_bruiser"
    assert not crossing(s, (0, 0), None, .026)[2]
    s["enemies"][1]["velocity"] = dict(x=550, y=0)
    s["enemies"][1]["position"] = dict(x=799, y=700)
    assert crossing(s, (0, 0), None, .026) is None
    s["enemies"][1]["is_attacking"] = True
    assert not crossing(s, (0, 0), None, .026)[2]


def direct(char="soldier", hp=35):
    return RosterBuild.from_state("character_"+char, 8, Counter(max_hp=hp, armor=1, speed=10),
                                  Counter(), hp, dict(weapons=[dict(id="weapon_revolver_1")]*6))


def offer(name, **stats):
    return dict(id=name, price=40, effects=[dict(key="stat_"+k, value=v) for k,v in stats.items()])


def test_king_shops_use_actual_hp_and_charge_only_for_distinct_items():
    # The first ten shops showed unadjusted HP, but already included
    # weapon-related attack speed and damage changes.
    common = ["coffee", "insanity", "gummy_berserker", "tree", "coffee", "head_injury"]
    items = [dict(id="item_"+name, tier=0) for name in common]
    state = dict(native_stats=True, items=items+[dict(id="character_king", tier=0)],
                 weapons=[dict(id="weapon_pistol_1"), dict(id="weapon_pistol_4")])
    stats = Counter(max_hp=26, percent_damage=60, attack_speed=65)
    def read():
        owned = Counter(i["id"] for i in state["items"])
        return RosterBuild.from_state("character_king", 10, stats, owned, 26, state)
    b = read()
    assert b.hp == b.stats["max_hp"] == 16
    assert stats["max_hp"] == 26 and b.stats["percent_damage"] == 60 and b.stats["attack_speed"] == 65
    def price(name, tier):
        c = dict(offer("item_"+name, attack_speed=10, percent_damage=-2), tier=tier)
        return attack_priority(b, c, 12., 100, {}, GUIDES[b.character])
    assert price("new_common", 0) == 0
    assert price("coffee", 0) > 0
    assert price("new_legendary", 3) > 0
    items = [dict(id="item_legendary", tier=3)]*2
    state["items"].extend(items)
    assert read().hp == 21
    assert stats["max_hp"] == 26


def test_baby_uses_current_weapon_slots_even_if_saved_level_is_stale():
    from brotato_ai.ui.build_guides import weapon_priority, filling_slots
    weapons = [dict(id="weapon_stick_1"), dict(id="weapon_stick_2")]
    def read(**kw):
        return RosterBuild.from_state("character_baby", 3, Counter(level=2, weapon_slot=3),
                                      Counter(), 15, dict(weapons=weapons, **kw))
    assert read().slots == 3
    assert read(weapon_slots=4).slots == 4
    assert read(weapon_slots=1).slots == 2
    assert filling_slots(read()) and weapon_priority(read(), "weapon_stick_3", 44.) > 0
    fallback = RosterBuild.from_state("character_baby", 3, Counter(level=2),
                                      Counter(), 15, dict(weapons=weapons))
    assert fallback.slots == 3


def test_handcuffs_cap_growth_and_absorb_later_hp_costs(tmp_path):
    from v4.d5_menu import D5Menu
    char = "character_generalist"
    raw = Counter(max_hp=96, ranged_damage=21, melee_damage=39)
    shop = dict(native_stats=True, hp_cap=74, weapons=[dict(id="weapon_ghost_scepter_1")]*3)
    b = RosterBuild.from_state(char, 14, raw, Counter(item_handcuffs=1), 96, shop)
    assert raw["max_hp"] == 96 and b.stats["max_hp"] == b.hp == 74
    assert b.stats["hp_excess"] == 22
    card = offer("item_test", max_hp=-2, melee_damage=3)
    old = deepcopy(card)
    assert b.capped_offer(card)["effects"] == [dict(key="stat_melee_damage", value=3)]
    assert card == old
    huge = b.capped_offer(offer("item_test", max_hp=-25))
    assert huge["effects"] == [dict(key="stat_max_hp", value=-3)]
    assert evaluate(char, [], [], dict(b.stats, max_hp=71), {}).health == 71
    menu = D5Menu(tmp_path/"missing", tmp_path, character=char, new_profile=True, difficulty=5)
    assert menu.rate_trade(b, offer("upgrade_max_hp_3", max_hp=9)) < 0
    assert menu.rate_trade(b, offer("item_test", max_hp=5), 200) == 0
    plain = RosterBuild.from_state(char, 14, raw, Counter(), 96, shop)
    assert plain.hp == 96 and plain.capped_offer(card) is card


def test_generalist_uses_raw_shop_totals_before_and_after_each_purchase():
    from math import exp
    gear = ["weapon_ghost_axe_1", "weapon_ghost_scepter_1"]
    values = {key:dict(sets=[], damage=base, cooldown=60-(2 if kind else 12), type=kind,
                       crit_chance=0., crit_damage=2., scaling_stats=[[int(effect_id(stat)), 1.]])
              for key, kind, base, stat in zip(gear, (0,1), (12,10), ("stat_melee_damage", "stat_ranged_damage"))}
    char = "character_generalist"
    stats = Counter(melee_damage=11, ranged_damage=3, max_hp=20)
    build = RosterBuild.from_state(char, 6, stats, Counter(), 20, dict(weapons=[dict(id=w) for w in gear]))
    # Exactly one attack per second for each weapon. 11/3 -> 17/8.
    assert evaluate(char, gear, gear, stats, values).dps == 29 + 18
    for change, total in [({"melee_damage": 1}, 30+19), ({"ranged_damage": 1}, 31+19),
                          ({"melee_damage": 2, "ranged_damage": 1}, 33+20)]:
        assert exp(attack_gain(build, change, values)/100.) == pytest.approx(total/47)
        assert exp(marginal_stats(build, change, values)/100.) == pytest.approx(total/47)
    assert stats == Counter(melee_damage=11, ranged_damage=3, max_hp=20)


def test_soldier_marginal_output_accounts_for_stationary_bonus_and_ignores_armor():
    from math import exp
    values = {"set_gun": [{}]*5, "weapon_revolver_1": dict(
        sets=["set_gun"], damage=15, cooldown=14, type=1, crit_chance=.03, crit_damage=2.,
        scaling_stats=[[int(effect_id("stat_ranged_damage")), 1.]])}
    b = direct()
    b.stats.update(percent_damage=50, attack_speed=50)
    assert exp(attack_gain(b, {"percent_damage": 25}, values)/100.) == pytest.approx(175/150)
    assert exp(attack_gain(b, {"ranged_damage": 3}, values)/100.) == pytest.approx(18/15)
    assert attack_gain(b, {"armor": 3}, values) == 0.
    assert attack_gain(b, {"ranged_damage": 2}, {}) is None
    assert b.stats["percent_damage"] == 50


def test_glass_cannon_lifts_high_armor_veto_but_keeps_one_hit_and_speed():
    glass = offer("item_glass_cannon", percent_damage=25, armor=-3)
    dodge = offer("upgrade_dodge", dodge=9)
    armor = offer("upgrade_armor", armor=3)
    def price(b, c, value=0., cash=150):
        # Match the live menu's selection for a saved Revolver run.
        return attack_priority(b, c, value, cash, {}, guide_for(b))
    assert price(direct(), glass) > 15
    assert price(direct(hp=12), glass) == 0
    assert price(direct(), dodge, 20.) == price(direct(), armor, 24.) == 0
    assert 0 < price(direct(), dodge, 20., None) < 2
    assert price(direct(hp=10), armor, 24.) > 5
    assert price(direct(), offer("item_heavy", percent_damage=20, speed=-13), 20.) == 0
    assert price(direct(), offer("item_power_generator", percent_damage=20, armor=-2)) == 0


@pytest.mark.parametrize("name", ["masochist", "bull", "golem", "pacifist", "streamer",
                                  "vampire", "lich", "technomage", "chunky", "beast_master"])
def test_mechanical_builds_keep_original_priority(name):
    b = direct(name)
    assert not record(b.character, 5)["attack_first"]
    assert attack_priority(b, offer("upgrade_dodge", dodge=9), 14., None, {}, GUIDES[b.character]) == 14.


def test_white_flag_cannot_repay_its_price_before_the_last_shop():
    b = direct()
    b.wave = 7
    b.stats["harvesting"] = 9
    choice = offer("item_white_flag", harvesting=5)
    choice.update(price=71)
    choice["effects"].append(dict(key="number_of_enemies", value=-5))
    assert attack_priority(b, choice, 19., 250, {}, GUIDES[b.character]) == 0.
    assert attack_priority(b, offer("item_fertilizer", harvesting=8), 19., 250, {},
                           GUIDES[b.character]) > 0.


def test_jack_can_finish_the_first_gentle_alien_purchase_after_shop_six():
    b = direct("jack")
    b.weapons = ("weapon_icicle_1",)*6
    b.stats.update(attack_speed=30, percent_damage=26)
    item = offer("item_gentle_alien", max_hp=2, percent_damage=5)
    item.update(price=51)
    item["effects"].append(dict(key="number_of_enemies", value=5))
    def value():
        return attack_priority(b, item, 0., 354, {}, GUIDES[b.character])
    assert value() > 0
    b.items[item["id"]] += 1
    assert value() == 0
    b.items.clear()
    b.weapons = b.weapons[:-1]
    assert value() == 0
    b.weapons += ("weapon_icicle_1",)
    b.wave = 10
    assert value() == 0


def test_jack_last_shop_uses_each_icicles_crit_cap_and_actual_scaling():
    b = direct("jack", hp=51)
    b.wave = 19
    purple, red = "weapon_icicle_3", "weapon_icicle_4"
    b.weapons = (purple,)*5+(red,)
    b.stats.update(crit_chance=75, percent_damage=142, armor=-6, elemental_damage=42)
    values = {name: dict(sets=[], damage=base, cooldown=40, type=1, crit_chance=crit,
                         crit_damage=scale, scaling_stats=[[int(effect_id("stat_elemental_damage")),1.]])
              for name,base,crit,scale in ((purple,30,.15,2.5), (red,40,.20,3.))}
    def value(item):
        return attack_priority(b, item, 28., 420, values, GUIDES[b.character])
    assert value(offer("item_metal_plate", armor=2, percent_damage=-3)) == 0.
    assert value(offer("item_little_muscley_dude", melee_damage=3, max_hp=5, range=-15)) == 0.
    assert value(offer("item_tree")) == 0.
    assert value(offer("item_sunglasses", crit_chance=10)) > 0
    b.stats["crit_chance"] = 85
    assert value(offer("item_sunglasses", crit_chance=10)) == 0.
    assert value(offer("item_fuel_tank", elemental_damage=4, max_hp=1)) > 0

