"""Local guide choices use only existing menu entries and observed movement."""
from collections import Counter
from copy import deepcopy

import pytest

from brotato_ai.control.trajectory import (
    Orbit, approach_fruit, avoid_contact, covered_pickup, hold_ground, masochist_contact, recovery_lap, safe_stop,
)
from brotato_ai.domain.decisions import HazardRisk
from brotato_ai.ui.build_guides import GUIDES, arms_reserve, opening, priority, reserve, starter_budget
from brotato_ai.ui.roster import RosterBuild
from v4.d5_menu import D5Menu


def equipment(char, weapon="scissors", n=4, wave=6, **stats):
    return RosterBuild.from_state("character_"+char, wave, Counter(stats), Counter(), 55,
                                  {"weapons": [dict(id="weapon_"+weapon+"_1") for _ in range(n)]})


def item(name, **values):
    return dict(id=name, price=26, effects=[dict(key="stat_"+k, value=v) for k, v in values.items()])


@pytest.mark.parametrize("char,weapon", [
    ("masochist", "scissors"), ("golem", "spiky_shield"), ("brawler", "claw"),
    ("cryptid", "dagger"), ("pacifist", "hand"), ("chunky", "chopper"), ("baby", "stick"),
    ("vampire", "spiky_shield"), ("king", "pistol"), ("hunter", "crossbow"),
    ("soldier", "revolver"), ("technomage", "wrench"), ("jack", "icicle"),
    ("lich", "sharp_tooth"), ("streamer", "wrench"), ("artificer", "shredder"),
    ("vagabond", "plank"), ("arms_dealer", "ghost_scepter"), ("generalist", "ghost_axe"),
])
def test_fresh_d5_uses_enabled_guide_opening_only(tmp_path, char, weapon):
    name = "character_"+char
    menu = D5Menu(tmp_path/"missing", tmp_path, character=name, new_profile=True,
                  difficulty=5, from_weapon=True)
    target = "weapon_"+weapon+"_1"
    other = "weapon_smg_1"
    controls = [dict(path=f"/root/WeaponSelection/Inventories/Elements/@InventoryElement@{n}",
                     button=True, item=i, enabled=True) for n,i in enumerate((other, target))]
    state = dict(scene="WeaponSelection", build=dict(character_id=name), ui=dict(opening=controls))
    before = deepcopy(state)
    assert menu.next_setup_choice(state)["selection"] == target
    assert state == before
    controls[1]["enabled"] = False
    assert menu.next_setup_choice(state)["selection"] == other
    assert opening(name, [other], []) is None
    assert GUIDES[name].source(name).startswith("https://brotato-builds.com/build")


def test_beast_master_opens_on_enabled_native_pet_without_weapon(tmp_path):
    char = "character_beast_master"
    menu = D5Menu(tmp_path/"missing", tmp_path, character=char, new_profile=True,
                  difficulty=5, from_weapon=True)
    options = ["item_lootworm", "item_bonk_dog", "weapon_smg_1"]
    controls = [dict(path=f"/root/WeaponSelection/Inventories/Elements/@InventoryElement@{n}",
                     button=True, enabled=True, item=k) for n, k in enumerate(options)]
    state = dict(scene="WeaponSelection", build=dict(character_id=char, weapons=[]),
                 ui=dict(opening=controls))
    assert menu.next_setup_choice(state)["selection"] == "item_bonk_dog"
    controls[1]["enabled"] = False
    assert menu.next_setup_choice(state)["selection"] == "item_lootworm"
    controls[0]["enabled"] = False
    assert menu.next_setup_choice(state) is None
    controls[1]["enabled"] = True
    state["build"]["character_id"] = "character_bull"
    assert menu.next_setup_choice(state) is None


def test_beast_master_ignores_normal_attack_speed_with_pet_only_damage(tmp_path):
    b = equipment("beast_master", n=0, wave=8, max_hp=38, melee_damage=13)
    b.items.update(item_ratzilla=6, item_bonk_dog=1, item_lootworm=1)
    menu = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    speed = item("upgrade_attack_speed_3", attack_speed=15)
    original = deepcopy(speed)
    assert menu.rate_trade(b, speed) < menu.rate_trade(b, item("upgrade_percent_damage_2", percent_damage=8))
    assert speed == original
    assert menu.rate_trade(b, dict(item("item_banner", range=20, attack_speed=10), price=100), 204) == 0
    magazine = dict(item("item_small_magazine", ranged_damage=2, attack_speed=10, percent_damage=-6), price=116)
    assert menu.rate_trade(b, magazine, 178) == 0
    b.items["item_improved_tools"] = 1
    b.items["item_bot_o_mine"] = 1
    assert menu.rate_trade(b, speed) > 0


def test_generalist_split_and_masochist_buys_scissors_or_legal_same_tier_promotions():
    assert opening("character_generalist", ["weapon_ghost_axe_1", "weapon_ghost_scepter_1"],
                   ["weapon_ghost_axe_1"]) == "weapon_ghost_scepter_1"
    b = equipment("masochist", n=5)
    assert priority(b, item("weapon_scissors_1"), 0, 30) > 90
    assert priority(b, item("weapon_ghost_axe_1"), 110, 30) == 0
    b = equipment("masochist", n=6)
    assert priority(b, item("weapon_scissors_1"), 0, 30) > 0
    assert priority(b, item("weapon_scissors_3"), 0, 30) == 0


def test_healing_and_early_economy_preserve_contact_build_and_reject_bad_synergies(tmp_path):
    b = equipment("masochist", hp_regeneration=20, armor=8, speed=4)
    m = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    assert m.rate_trade(b, item("upgrade_lifesteal", lifesteal=3)) > 0
    assert m.rate_trade(b, item("upgrade_dodge", dodge=6)) < 0
    potato = item("item_potato", max_hp=3, hp_regeneration=2, lifesteal=1, percent_damage=5,
                  attack_speed=5, speed=3, dodge=3, armor=1, luck=5)
    assert m.rate_trade(b, potato) >= 3
    assert m.rate_trade(b, item("item_leather_vest", armor=2, dodge=6), 105) == 0
    assert m.rate_trade(b, item("item_barricade", speed=-5), 100) == 0
    assert m.rate_trade(b, item("item_tardigrade"), 100) == 0
    assert m.rate_trade(b, item("item_triangle_of_power", percent_damage=20), 100) == 0
    assert m.rate_trade(b, item("item_blood_donation"), 130) > 0
    b.items["item_blood_donation"] = 1
    assert m.rate_trade(b, item("item_bloody_hand"), 130) == 0
    assert m.rate_trade(b, item("item_scar"), 130) > 10
    assert m.rate_trade(b, item("item_torture"), 130) == 0
    assert m.rate_trade(b, item("item_mastery", melee_damage=6), 130) == 0


@pytest.mark.parametrize("char", [
    "arms_dealer", "pacifist", "soldier", "technomage", "bull", "lich", "masochist"])
def test_harvesting_cannot_resurrect_a_rejected_periodic_health_cost(tmp_path, char):
    b = equipment(char, n=0 if char == "bull" else 6, wave=9,
                  harvesting=117, armor=-1, lifesteal=4, hp_regeneration=0, speed=16)
    m = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    donation = dict(item("item_blood_donation", harvesting=40), price=98)
    donation["effects"].append(dict(key="lose_hp_per_second", value=1))
    assert m.rate_trade(b, donation, 213) == 0
    assert m.rate_trade(b, donation) < 0
    assert priority(b, dict(donation, id="item_new_cost"), 0., 213) == 0.
    if char in ("bull", "lich", "masochist"):
        b.stats.update(hp_regeneration=18, lifesteal=10)
        assert m.rate_trade(b, donation, 213) > 0
        b.items["item_blood_donation"] = 1
        assert m.rate_trade(b, donation, 213) == 0


def test_masochist_axe_opener_and_scissors_fallback_keep_separate_weapons():
    offered = ["weapon_scissors_1", "weapon_ghost_axe_1", "weapon_rock_1"]
    assert opening("character_masochist", offered, []) == "weapon_ghost_axe_1"
    assert opening("character_masochist", offered[:1], []) == "weapon_scissors_1"
    b = equipment("masochist", "ghost_axe", n=2, wave=3, hp_regeneration=20, armor=7)
    assert priority(b, item("weapon_ghost_axe_1"), 0, 50) > 100
    assert priority(b, item("weapon_ghost_flint_1"), 0, 50) > 100
    assert priority(b, item("weapon_scissors_1"), 90, 50) == 0
    assert priority(b, item("weapon_power_fist_3"), 0, 180) == 0
    b.wave = 10
    assert priority(b, item("weapon_power_fist_3"), 0, 180) > 100
    b.weapons += ("weapon_ghost_flint_2", "weapon_ghost_flint_2")
    assert priority(b, item("weapon_ghost_flint_1"), 90, 50) == 0
    assert priority(b, item("weapon_ghost_flint_2"), 90, 50) == 0
    b.weapons += ("weapon_ghost_axe_1", "weapon_ghost_axe_2")
    assert priority(b, item("weapon_ghost_flint_2"), 90, 50) > 0
    assert priority(b, item("weapon_ghost_flint_1"), 90, 50) == 0
    b = equipment("masochist")
    assert priority(b, item("weapon_ghost_axe_1"), 90, 50) == 0


def test_scissors_value_burst_protection_once_healing_is_online(tmp_path):
    b = equipment("masochist", n=6, wave=9, hp_regeneration=25, armor=11, lifesteal=2)
    m = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    armor = item("upgrade_armor_1", armor=1)
    leech = item("upgrade_lifesteal_2", lifesteal=2)
    assert m.rate_trade(b, armor) > m.rate_trade(b, leech) > 0
    assert m.rate_trade(b, item("item_helmet", armor=1, speed=-2), 125) == 0
    fast = item("upgrade_speed_2", speed=6)
    assert priority(b, fast, 0, None) > 0
    b.stats["speed"] = 40
    assert priority(b, fast, 0, None) == 0
    b.stats["hp_regeneration"] = 15
    assert m.rate_trade(b, armor) < m.rate_trade(b, leech)
    b.stats["hp_regeneration"] = 25
    b.weapons = b.weapons[:-1]
    assert m.rate_trade(b, armor) < m.rate_trade(b, leech)


def test_scissors_value_only_the_part_of_extra_hp_needed_for_a_burst():
    b = equipment("masochist", n=6, wave=12, hp_regeneration=37, armor=11)
    more = item("upgrade_max_hp_1", max_hp=3)
    less = item("item_injection", max_hp=-2)
    b.hp = 47
    low = priority(b, more, 0, None)
    cost = priority(b, less, 0, None)
    b.hp = 57
    middle = priority(b, more, 0, None)
    b.hp = 70
    assert low > middle > priority(b, more, 0, None) > 0
    assert cost < priority(b, less, 0, None) < 0
    b.hp = 47
    b.stats["armor"] = 20
    assert priority(b, more, 0, None) < middle


def test_masochist_generator_counts_speed_only_with_visible_scaling(tmp_path):
    b = equipment("masochist", n=6, wave=11, speed=11, percent_damage=-70)
    m = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    generator = item("item_power_generator", percent_damage=-5)
    generator["price"] = 147
    assert m.rate_trade(b, generator, 230) == 0
    generator["effects"].append(dict(key="stat_percent_damage", stat_scaled="stat_speed",
                                     nb_stat_scaled=1, value=1))
    original = deepcopy(generator)
    assert m.rate_trade(b, generator, 230) > 0
    assert generator == original
    b.stats["speed"] = 0
    assert m.rate_trade(b, generator, 230) == 0


def test_hold_income_near_turrets_and_spend_for_the_last_wave():
    b = equipment("streamer", "wrench", 6, 12)
    assert reserve(b) == 834
    b.wave = 19
    assert reserve(b) == 0
    assert reserve(equipment("streamer", "wrench", 3, 12)) == 0
    s = dict(phase="combat", player=dict(position=dict(x=900,y=650), health=50, max_health=50),
             combat=dict(character_id="character_streamer", weapon_range=160, melee_count=6),
             enemies=[], turrets=[dict(x=1290, y=580), dict(x=1320, y=710)],
             wave=dict(number=10, time_left=40))
    safe = [HazardRisk()]*9
    orbit = Orbit()
    assert avoid_contact(s, safe, 3, orbit=orbit) == 4 and orbit.tactic == "cluster"
    s["player"]["position"]["x"] = 1300
    assert avoid_contact(s, safe, 3, orbit=orbit) == 0 and orbit.tactic == "bank"
    s["wave"]["number"] = 20
    assert not safe_stop(s, safe, None)


def test_vagabond_fifth_quarterstaff_and_last_slot_for_elemental_weapon():
    b = equipment("vagabond", wave=10)
    b.weapons = ("weapon_plank_3", "weapon_icicle_3", "weapon_torch_4", "weapon_cacti_club_3")
    staff = "weapon_fighting_stick_2"
    assert priority(b, item("weapon_fighting_stick_1"), 70, 171) == 0
    assert priority(b, item(staff), 0, 171) > 0
    b.weapons += (staff,)
    assert priority(b, item("weapon_fighting_stick_3"), 100, 171) == 0
    assert priority(b, item("weapon_thunder_sword_3"), 0, 366) > 0


def test_shotgun_soldier_and_revolver_fallback_do_not_mix():
    shotgun = "weapon_double_barrel_shotgun_1"
    revolver = "weapon_revolver_1"
    assert opening("character_soldier", [revolver, shotgun], []) == shotgun
    s = equipment("soldier", "double_barrel_shotgun", 3)
    r = equipment("soldier", "revolver", 3)
    assert priority(s, item(shotgun), 0, 100) > 100
    assert priority(s, item(revolver), 140, 100) == 0
    assert priority(r, item(revolver), 0, 100) > 100
    assert priority(r, item(shotgun), 140, 100) == 0
    coil = dict(id="item_coil", price=120, effects=[dict(key="knockback", value=5)])
    assert priority(s, coil, 0, 140) > priority(s, dict(coil, effects=[]), 0, 140)
    s.weapons = (shotgun[:-1]+"3",)*6
    assert priority(s, item(s.weapons[0]), 90, 150) == 0


def test_shotgun_cooldown_leaves_time_to_move_between_volleys():
    gun = dict(id="weapon_double_barrel_shotgun_1", cooldown_seconds=.12, ready=False)
    s = dict(phase="combat", player=dict(position=dict(x=900,y=650)),
             combat=dict(character_id="character_soldier", weapons=[gun], weapon_range=380),
             enemies=[dict(position=dict(x=1100,y=650))])
    safe = [HazardRisk()]*9
    assert not safe_stop(s, safe, None, interval_ms=42)
    assert safe_stop(s, safe, None, interval_ms=80)
    assert not safe_stop(s, safe, None, interval_ms=4500)
    gun["cooldown_seconds"] = .08
    assert safe_stop(s, safe, None, interval_ms=42)
    s["attack_indicators"] = [{}]
    assert not safe_stop(s, safe, None, interval_ms=42)


def test_soldier_moves_when_every_gun_is_reloading_then_stops_to_shoot():
    gun = dict(id="weapon_revolver", cooldown_seconds=1.3, ready=False)
    s = dict(phase="combat", player=dict(position=dict(x=900,y=650)),
             combat=dict(character_id="character_soldier", weapons=[gun, dict(gun)], weapon_range=400),
             enemies=[dict(position=dict(x=1100,y=650))])
    safe = [HazardRisk()]*9
    assert not safe_stop(s, safe, None)
    gun["cooldown_seconds"] = .15
    assert safe_stop(s, safe, None)
    assert not safe_stop(s, [HazardRisk(projectile=.3)]*9, None)


def test_only_controlled_contact_when_close_healthy_and_able_to_heal():
    s = dict(phase="combat", player=dict(position=dict(x=900, y=650), health=45, max_health=50),
             combat=dict(character_id="character_masochist", weapon_range=150, melee_count=1,
                         weapons=[dict(id="weapon_scissors", ready=True)],
                         hud_stats=dict(percent_damage=-26, armor=10, hp_regeneration=24)),
             enemies=[dict(position=dict(x=985,y=650), id="baby_alien", contact_damage=11)],
             wave=dict(number=10, time_left=21))
    safe = [HazardRisk()]*9
    orbit = Orbit()
    assert avoid_contact(s, safe, 1, orbit=orbit) == 0 and orbit.tactic == "brace"
    helmet = deepcopy(s)
    helmet["wave"]["number"] = 4
    helmet["enemies"][0].update(id="helmet_alien", contact_damage=6)
    assert masochist_contact(helmet, safe) == 0
    for damage in (0, 15):
        helmet["enemies"][0].update(contact_damage=damage)
        assert masochist_contact(helmet, safe) is None
    for change in ("hurt", "regen", "late", "elite", "cost", "warning", "bullets"):
        t = deepcopy(s)
        risks = safe
        if change == "hurt": t["player"]["health"] = 25
        if change == "regen": t["combat"]["hud_stats"]["hp_regeneration"] = 6
        if change == "late": t["wave"]["number"] = 20
        if change == "elite": t["enemies"][0]["is_elite"] = True
        if change == "cost": t["enemies"][0]["contact_damage"] = 35
        if change == "warning": t["attack_indicators"] = [dict(radius=100)]
        if change == "bullets": risks = [HazardRisk(projectile=.1)]*9
        assert masochist_contact(t, risks) is None, change


def test_masochist_mixed_pack_approaches_only_the_clear_side():
    s = dict(player=dict(position=dict(x=960, y=768), health=45, max_health=50),
             combat=dict(character_id="character_masochist", move_speed=460, melee_count=3,
                         weapons=[dict(id="weapon_scissors", ready=True)],
                         hud_stats=dict(percent_damage=-65, armor=12, hp_regeneration=25)),
             enemies=[dict(position=dict(x=1110,y=768), id="baby_alien", contact_damage=7),
                      dict(position=dict(x=665,y=768), id="pursuer", contact_damage=16)],
             wave=dict(number=8, time_left=28))
    assert masochist_contact(s, [HazardRisk()]*9) == 4
    s["enemies"][1]["position"]["x"] = 1240
    assert masochist_contact(s, [HazardRisk()]*9) is None
    s["enemies"][1]["position"]["x"] = 780
    assert masochist_contact(s, [HazardRisk()]*9) is None


def test_underpowered_scissors_and_hurt_brawler_stop_diving_into_pursuers():
    s = dict(phase="combat", player=dict(position=dict(x=810, y=155), health=38, max_health=38),
             combat=dict(character_id="character_masochist", move_speed=463, melee_count=3,
                         weapons=[dict(id="weapon_scissors", damage=4, cooldown_frames=23, ready=True)]*3,
                         hud_stats=dict(percent_damage=-75, armor=10, hp_regeneration=30)),
             enemies=[dict(position=dict(x=1110,y=y), id="pursuer", health=85, contact_damage=18)
                      for y in range(100, 290, 45)], wave=dict(number=11, time_left=50))
    assert recovery_lap(s)
    orbit = Orbit()
    avoid_contact(s, [HazardRisk()]*9, 4, 3, orbit)
    assert orbit.active and orbit.tactic == "recover"
    s["combat"]["hud_stats"]["percent_damage"] = 5
    assert not recovery_lap(s)
    s["combat"]["character_id"] = "character_brawler"
    assert not recovery_lap(s)
    s["player"]["health"] = 18
    assert recovery_lap(s)


def test_preserve_two_cheap_rolls_without_losing_a_lifesaving_or_core_offer():
    b = equipment("masochist", n=1, wave=1)
    assert starter_budget(b, item("item_butterfly", lifesteal=2), 39, 0)
    assert not starter_budget(b, item("item_butterfly", lifesteal=2), 39, 2)
    assert not starter_budget(b, item("item_blood_donation"), 39, 0)
    assert starter_budget(b, item("item_bot_o_mine"), 20, 0)
    assert not starter_budget(b, item("weapon_scissors_1"), 20, 0)
    b.hp = 11
    assert not starter_budget(b, item("item_alien_worm", max_hp=3), 39, 0)


def test_hunter_prices_permanent_cap_against_one_late_hit(tmp_path):
    c = "character_hunter"
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character=c, difficulty=5)
    cuffs = item("item_handcuffs", ranged_damage=8, melee_damage=8, elemental_damage=8)
    cuffs["effects"].append(dict(key="hp_cap", value=0))
    cuffs["price"] = 116
    b = equipment("hunter", "crossbow", 6, 5, armor=3, attack_speed=40, range=145)
    b.hp = b.stats["max_hp"] = 10.72
    assert menu.rate_trade(b, cuffs, 195) == 0
    assert menu.rate_trade(b, cuffs, 60) == 0
    assert menu.rate_trade(b, cuffs) < 0
    b.hp = b.stats["max_hp"] = 27.9
    assert menu.rate_trade(b, cuffs, 195) == 0
    b.hp = b.stats["max_hp"] = 28
    assert menu.rate_trade(b, cuffs, 195) > 0


def test_bull_uses_all_three_blast_stats_and_values_early_speed():
    b = equipment("bull", n=0, wave=3, armor=10, hp_regeneration=21, melee_damage=1)
    damage = [b.score(item("upgrade_"+k, **{k: 1})) for k in (
        "melee_damage", "elemental_damage", "ranged_damage")]
    assert damage[0] == pytest.approx(damage[1])
    assert damage[0] == pytest.approx(damage[2])
    assert b.score(item("upgrade_speed_1", speed=3)) > b.score(item("upgrade_harvesting_1", harvesting=5))
    assert b.score(item("upgrade_hp_regeneration_2", hp_regeneration=3)) > 19


def test_timing_pet_tags_and_native_item_names():
    trees = equipment("cryptid", "dagger", wave=1)
    pet = item("item_lootworm")
    assert priority(trees, pet, 28, 40) == 0 and priority(trees, pet, 28, None) < 0
    trees.wave = 14
    assert priority(trees, pet, 28, 250) > 0
    b = equipment("brawler", "claw", 6, 4)
    assert priority(b, item("item_plant"), 1, 55) > 10
    b.wave = 16
    assert priority(b, item("item_plant"), 1, 55) == 1
    assert priority(b, item("item_handcuffs"), 50, 55) == 0
    power = item("item_triangle_of_power", percent_damage=20, armor=1)
    assert priority(b, power, 50, 430) == 0
    assert priority(b, power, 50, None) < 0
    p = equipment("beast_master", n=0, wave=4)
    assert priority(p, dict(item("item_bonk_dog"), tags=["pet"]), 0, 65) >= 100
    assert priority(equipment("bull", n=0), item("item_potion"), 0, 115) > 15
    assert priority(equipment("technomage", "wrench"), item("item_scared_sausage"), 0, 115) > 15


def positioned(char):
    return dict(phase="combat", player=dict(position=dict(x=500, y=740), health=60, max_health=60),
                combat=dict(character_id="character_"+char, move_speed=460, tactic_items={}),
                wave=dict(number=14, time_left=35), enemies=[dict(id="chaser", position=dict(x=140, y=740))])


def test_arms_dealer_keeps_money_for_new_weapons_after_tractor(tmp_path):
    b = equipment("arms_dealer", "chopper", 3, 8, max_hp=38, speed=10, attack_speed=22)
    b.weapons = ("weapon_chopper_1", "weapon_taser_1", "weapon_fighting_stick_1")
    assert arms_reserve(b) == 36 + 9 + 12
    assert arms_reserve(b, paid=1, free=1) == 36 + 12
    assert arms_reserve(b, free=2) == 36
    menu = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    missile = dict(item("item_missile", percent_damage=10, attack_speed=-4), price=84)
    tractor = dict(item("item_tractor", harvesting=40, percent_damage=-8), price=127)
    assert menu.rate_trade(b, tractor, 211) > 0
    assert menu.rate_trade(b, missile, 84) == 0
    assert menu.rate_trade(b, missile, 141) > 0
    assert menu.rate_trade(b, missile, None) > 0
    assert menu.rate_trade(b, dict(id="weapon_taser_2", price=12), 12) > 0
    for count, want in ((2, 0), (4, 33), (5, 21), (6, 0)):
        assert arms_reserve(equipment("arms_dealer", "knife", count, 8)) == want
    assert arms_reserve(equipment("pacifist", "hand", 4, 8)) == 0


def test_chunky_scores_fixed_speed_armor_and_preserves_consumable_heal(tmp_path):
    b = equipment("chunky", "chopper", 6, 8, max_hp=74, speed=0)
    menu = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    helmet = item("item_helmet", armor=1, speed=-2)
    assert b.score(helmet) == b.score(item("item_helmet", armor=1)) > 0
    assert menu.rate_trade(b, helmet, 75) > 0
    assert menu.rate_trade(b, item("item_alien_worm", max_hp=3, hp_regeneration=2), 75) == 0
    assert menu.rate_trade(b, item("item_handcuffs", melee_damage=8), 75) == 0


@pytest.mark.parametrize("modifier", ["plastic_explosive", "dynamite"])
def test_chunky_needs_a_blast_before_explosion_bonuses(tmp_path, modifier):
    b = equipment("chunky", "chopper", 6, 11, max_hp=87.5, armor=10, attack_speed=25)
    b.items["item_alien_eyes"] = 1
    menu = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    offer = dict(id="item_"+modifier, price=130,
                 effects=[dict(key="explosion_size" if modifier == "plastic_explosive"
                               else "explosion_damage", value=25)])
    assert menu.rate_trade(b, offer, 426) == 0
    assert menu.rate_trade(b, offer) < 0
    for key in ("item_spicy_sauce", "item_rip_and_tear", "item_landmines"):
        b.items[key] = 1
        assert menu.rate_trade(b, offer, 426) > 0
        del b.items[key]


def test_chunky_stone_skin_requires_permanent_armor_and_room_for_hp(tmp_path):
    b = equipment("chunky", "chopper", 6, 11, max_hp=87.5, armor=10, attack_speed=25)
    b.hp = 87.5
    menu = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    offer = dict(id="item_stone_skin", price=180, effects=[
        dict(key="stat_max_hp", stat_scaled="stat_armor", nb_stat_scaled=1, value=1),
        dict(key="stat_attack_speed", value=-6)])
    before = deepcopy(offer)
    assert menu.rate_trade(b, offer, 426) > 0
    b.stats["armor"] = 0
    assert menu.rate_trade(b, offer, 426) == 0
    b.stats.update(armor=10, hp_cap=87.5)
    b.items["item_handcuffs"] = 1
    assert menu.rate_trade(b, offer, 426) == 0
    assert offer == before


def test_arms_dealer_torture_blocks_redundant_heals_but_retains_damage_links(tmp_path):
    b = equipment("arms_dealer", "plank", 6, 11, max_hp=67, attack_speed=18)
    menu = D5Menu(tmp_path/"missing", tmp_path, character=b.character, new_profile=True, difficulty=5)
    monkey = dict(item("item_cute_monkey", ranged_damage=-1), price=60)
    monkey["effects"].append(dict(key="heal_when_pickup_gold", value=8))
    assert menu.rate_trade(b, monkey, 103) > 0
    b.items["item_torture"] = 1
    assert menu.rate_trade(b, monkey, 103) == 0
    assert menu.rate_trade(b, monkey) < 0
    assert menu.rate_trade(b, item("item_garden"), 260) == 0
    b.items["item_spicy_sauce"] = 1
    assert menu.rate_trade(b, item("item_garden"), 260) > 0
    assert menu.rate_trade(b, item("upgrade_hp_regeneration", hp_regeneration=4)) < 0
    mixed = item("item_potato", hp_regeneration=2, armor=2, lifesteal=1)
    before = deepcopy(mixed)
    assert b.torture_offer(mixed)["effects"] == [dict(key="stat_armor", value=2)]
    b.weapons = ("weapon_sharp_tooth_2",)
    assert b.torture_offer(mixed)["effects"] == mixed["effects"][1:]
    assert mixed == before


def test_torture_does_not_use_fruit_to_recover_missing_hp():
    s = positioned("arms_dealer")
    s["player"]["health"] = 32
    s["pickups"] = [dict(id="consumable_fruit", category="healing", position=dict(x=680, y=740))]
    safe = [HazardRisk()]*9
    assert approach_fruit(s, safe, None) == 4
    s["combat"]["tactic_items"] = {"item_torture": 1}
    assert approach_fruit(s, safe, None) is None
    s["combat"]["tactic_items"]["item_spicy_sauce"] = 1
    assert approach_fruit(s, safe, None) == 4


def test_chunky_paths_between_safe_fruit_only_if_healing_or_extra_stomach():
    s = positioned("chunky")
    s["pickups"] = [dict(id="consumable_fruit", category="healing", position=dict(x=x, y=740))
                    for x in [360, 708, 752]]
    safe = [HazardRisk()]*9
    assert approach_fruit(s, safe, None) is None
    s["combat"]["tactic_items"] = {"item_extra_stomach": 1}
    assert approach_fruit(s, safe, None) == 4
    s["combat"]["tactic_items"] = {}
    s["player"]["health"] = 59
    assert approach_fruit(s, safe, None) == 4
    assert approach_fruit(s, [HazardRisk(projectile=.2)]*9, None) is None
    s["pickups"][1]["id"] = "consumable_poisoned_fruit"
    assert approach_fruit(s, safe, None) == 3


@pytest.mark.parametrize("wave,elite,count", [(20, False, 1), (15, True, 1), (12, False, 40)])
def test_chunky_needs_healing_reach_and_an_exit_during_pressure(wave, elite, count):
    import numpy as np
    s = positioned("chunky")
    s["wave"]["number"] = wave
    s["enemies"] = [dict(s["enemies"][0], is_elite=elite)] * count
    s["pickups"] = [dict(id="consumable_fruit", category="healing", position=dict(x=738, y=740))]
    s["player"]["health"] = 45
    s["_input_delay_s"] = .04
    safe = [HazardRisk()]*9
    routes = np.ones((9,9))
    routes[4,4] = 0.
    def steer(old=4, blocked=()):
        return approach_fruit(s, safe, np.zeros(9), routes=routes, previous=old, blocked=blocked)
    assert steer() is None
    routes[4,6] = .1
    assert steer() == 4
    assert steer(old=3) is None  # old input takes the fruit beyond 540 ms of travel
    assert steer(blocked=(4,)) is None and steer(blocked=(6,)) is None
    routes[4,4] = 1.
    assert steer() is None
    routes[4,4] = 0.
    s["wave"]["time_left"] = .3
    assert steer() is None
    s["wave"]["time_left"] = 40
    s["player"]["health"] = 59
    assert steer() is None
    s["player"]["health"] = 45
    s["combat"]["character_id"] = "character_glutton"
    assert steer() is None


def test_artificer_center_and_turret_watch_never_override_danger():
    s = positioned("artificer")
    s["combat"]["ranged_count"] = 4
    safe = [HazardRisk()]*9
    assert hold_ground(s, safe, None, None) == (4,"center")
    s["enemies"][0]["position"]["x"] = 260
    assert hold_ground(s, safe, None, None) is None
    s = positioned("technomage")
    s["turrets"] = [dict(x=480,y=y) for y in (590,700,860)]
    assert hold_ground(s, safe, None, None) == (0,"turret_hold")
    assert hold_ground(s, [HazardRisk(projectile=.1)]*9, None, None) is None
    s["enemies"][0]["is_elite"] = True
    assert hold_ground(s, safe, None, None) is None


def test_technomage_keeps_one_covered_trip_across_a_cluster_boundary():
    s = positioned("technomage")
    s.update(enemies=[], turrets=[dict(x=500, y=740)] + [dict(x=890, y=y) for y in (690, 740, 790)])
    safe, orbit = [HazardRisk()]*9, Orbit()
    assert avoid_contact(s, safe, 3, 3, orbit) == 4 and orbit.tactic == "cluster"
    for x in range(500, 269, -20):
        s["player"]["position"]["x"] = x
        assert avoid_contact(s, safe, 3, 3, orbit, pickup=(240., 740.)) == 3
        assert orbit.tactic == "covered_pickup"
    assert avoid_contact(s, safe, 3, 3, orbit) == 4 and orbit.tactic == "cluster"


def test_covered_trip_drops_for_threats_uncovered_goal_or_different_build():
    s = positioned("technomage")
    s["turrets"] = [dict(x=500, y=740)]
    s["enemies"][0]["position"]["x"] = 1100
    safe = [HazardRisk()]*9
    def keep(state=s, goal=(680.,740.), action=4, risk=safe, costs=None, blocked=(), lag=(0,0,0)):
        return covered_pickup(state, goal, action, risk, costs, blocked, lag)
    assert keep()
    assert not keep(goal=(830.,740.))
    assert not keep(action=3)
    assert not keep(blocked=(4,))
    assert not keep(costs=[.19]*9)
    assert not keep(lag=(.04,0,450), risk=[HazardRisk(projectile=.1)]*9)
    assert not keep(dict(s, attack_indicators=[{}]))
    assert not keep(dict(s, wave=dict(number=20, time_left=45)))
    assert not keep(dict(s, enemies=[dict(position=dict(x=550, y=999))]))
    assert not keep(dict(s, enemies=[dict(position=dict(x=1800, y=740), is_elite=True)]))
    assert not keep(dict(s, combat=dict(s["combat"], character_id="character_streamer")))


def test_only_follow_visible_owned_support_pets_and_require_full_army_to_hold():
    s = positioned("beast_master")
    safe = [HazardRisk()]*9
    s["combat"]["aura_pets"] = [dict(id="doc_moth",position=dict(x=850,y=740))]
    assert hold_ground(s, safe, None, None) is None
    s["combat"]["tactic_items"] = {"item_doc_moth": 1, "pets": 9}
    assert hold_ground(s, safe, None, None) == (4,"aura")
    s["combat"]["aura_pets"][0]["position"]["x"] = 600
    assert hold_ground(s, safe, None, None) is None
    s["combat"]["tactic_items"]["pets"] = 15
    assert hold_ground(s, safe, None, None) == (0,"pet_hold")
    s["enemies"][0]["position"]["x"] = 350
    assert hold_ground(s, safe, None, None) is None


def test_lich_only_holds_for_one_recoverable_hit_with_active_swing_and_full_health():
    from brotato_ai.control.trajectory import lich_guard
    s = positioned("lich")
    safe = [HazardRisk()]*9
    s["combat"].update(weapons=[dict(id="weapon_sharp_tooth", ready=True)]*4,
                       hud_stats=dict(hp_regeneration=11,lifesteal=12,armor=12))
    s["enemies"][0].update(position=dict(x=590,y=740), contact_damage=10)
    orbit = Orbit()
    assert avoid_contact(s, safe, 3, 3, orbit) == 0 and orbit.tactic == "lich_guard"
    assert not lich_guard(s, [HazardRisk(projectile=.05)]*9)
    for bad in ("crowd", "weak", "hurt", "boss", "damage", "blood", "cooldown"):
        t = deepcopy(s)
        if bad == "crowd": t["enemies"].append(t["enemies"][0])
        if bad == "weak": t["combat"]["hud_stats"]["lifesteal"] = 5
        if bad == "hurt": t["player"]["health"] = 58
        if bad == "boss": t["enemies"][0]["is_boss"] = True
        if bad == "damage": t["enemies"][0]["contact_damage"] = 27
        if bad == "blood": t["combat"]["tactic_items"] = {"item_bloody_hand": 1}
        if bad == "cooldown": t["combat"]["weapons"][0]["ready"] = False
        assert not lich_guard(t, safe), bad

