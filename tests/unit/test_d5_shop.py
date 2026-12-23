"""Danger 5 menu regressions with native actions and no dependency on a real save."""
import json
from collections import Counter

import pytest

from brotato_ai.ui.smg_survival import STATS, Build, reroll_fee, smg_tier, stat_changes
from v4.d5_menu import D5Menu, effect_id, snapshot, starting_choice, validate


def offer(name, price=20, **effects):
    return dict(id=name, price=price, tier=0, affordable=True, locked=False,
                effects=[dict(key="stat_"+k, value=v) for k, v in effects.items()])


def shop_action(choice, *, button="BuyButton", enabled=True, index=0):
    return dict(id=f"/Shop/ShopItem{index}/PanelContainer/{button}", name=button, role="buy",
                enabled=enabled, choice=choice)


def test_title_selects_only_enabled_unique_start():
    prefix = "/root/TitleScreen/Menus/MainMenu/MarginContainer/VBoxContainer/HBoxContainer/ButtonsLeft/"
    start = dict(path=prefix+"StartButton", button=True, enabled=True)
    other = [dict(start, path=prefix+b) for b in ("ContinueButton", "RestartButton", "OptionsButton")]
    assert starting_choice([start, *other], 0) == dict(selection="start", path=start["path"])
    assert not starting_choice([start, start], 0)
    assert not starting_choice([dict(start, enabled=False), *other], 0)
    assert not starting_choice([start], 1)
    assert not starting_choice([start], 4)
    assert not starting_choice([start], -1)


@pytest.mark.parametrize("step,scene,item,other", [
    (1, "CharacterSelection", "character_well_rounded", "character_random"),
    (2, "WeaponSelection", "weapon_smg_1", "weapon_smg_2"),
    (3, "DifficultySelection", "difficulty_5", "difficulty_0"),
])
def test_setup_uses_game_ids_in_the_correct_grid(step, scene, item, other):
    path = f"/root/{scene}/MarginContainer/VBoxContainer/Inventories/Inventory1/@InventoryElement@816"
    button = dict(path=path, item=item, enabled=True, button=True)
    alternate = dict(button, path=path[:-3]+"650", item=other, focused=True)
    expected = dict(selection=item, path=path)
    assert starting_choice([alternate, button], step) == expected
    assert starting_choice([button, alternate], step) == expected
    assert starting_choice([alternate], step) is None
    assert starting_choice([dict(button, enabled=False)], step) is None
    assert starting_choice([dict(button, path=path.replace(scene, "Shop"))], step) is None
    assert starting_choice([dict(button, path=path.replace("Inventories", "Description"))], step) is None
    assert starting_choice([button, dict(alternate, item=item)], step) is None
    assert starting_choice([button], step+1) is None


def shop(*actions, wave=8, cash=50):
    return dict(phase="shop", wave=dict(number=wave), counters=dict(materials=cash),
                build=dict(weapons=[dict(id="weapon_smg_1")]*5, items=[]),
                ui=dict(actions=[*actions, dict(id="/Shop/GoButton", name="GoButton",
                                               role="next_wave", enabled=True)]))


@pytest.fixture
def build():
    return Build(8, (1, 1, 1, 1, 1, 3), Counter(speed=11, armor=2, ranged_damage=5), Counter(), 25)


def test_wave_eight_upgrade_ranking(build):
    assert build.score(offer("upgrade_ranged_damage_3", ranged_damage=3)) > build.score(
        offer("upgrade_speed_3", speed=9))
    assert build.score(offer("upgrade_armor_2", armor=2)) > build.score(
        offer("upgrade_crit_chance_1", crit_chance=3))
    build.stats["speed"] = 3
    assert build.score(offer("upgrade_speed_1", speed=3)) > build.score(
        offer("upgrade_percent_damage_1", percent_damage=5))


def test_prefer_first_pierce_and_first_lifesteal(build):
    shot = offer("item_sharp_bullet", percent_damage=-5)
    shot["effects"].append(dict(key="piercing", value=1))
    assert build.score(shot) > 30
    build.stats["piercing"] = 1
    assert build.score(shot) < 14
    bat = offer("item_bat", lifesteal=2)
    assert build.score(bat) > 7
    build.stats["lifesteal"] = 10
    assert build.score(bat) < 4


def test_upgrades_require_an_actual_merge_or_empty_slot(build):
    assert smg_tier("weapon_smg_x") == 0
    assert build.score(offer("weapon_smg_1")) > 0
    assert build.score(offer("weapon_smg_2")) <= 0
    assert build.score(offer("weapon_smg_4")) <= 0
    assert build.score(offer("weapon_rifle_1")) <= 0
    build.guns = (1, 3)
    assert build.score(offer("weapon_smg_4")) > 80


@pytest.mark.parametrize("item", ["hourglass", "broken_hourglass", "ball_and_chain",
                                  "weird_ghost", "shackles", "blood_donation"])
def test_hazard_items_do_not_win_on_attractive_stats(build, item):
    assert build.buy_priority(offer("item_"+item, max_hp=100), 1000) == 0


def test_refresh_and_signed_stats():
    assert reroll_fee(8, 0) == 9 and reroll_fee(8, 3) == 18
    assert reroll_fee(8, 3, free=1) == 0 and reroll_fee(8, 3, reduction=50) == 9
    c = offer("item_x", armor=-2)
    c["effects"].append(dict(key="stat_armor", custom_key="temporary", value=50))
    assert stat_changes(c)["armor"] == -2
    c["effects"].append(dict(key="stat_attack_speed", stat_scaled="living_enemy", value=1))
    assert stat_changes(c) == {"armor": -2}


def test_boss_and_delayed_damage(build):
    ring = offer("item_vigilante_ring", 184)
    ring["effects"].append(dict(key="stat_percent_damage", custom_key="stats_end_of_wave", value=3))
    assert not stat_changes(ring)
    assert build.buy_priority(ring, 320) > 0
    build.wave = 19
    assert build.buy_priority(ring, 320) == 0
    bullet = offer("item_silver_bullet", 160)
    bullet["effects"].append(dict(key="damage_against_bosses", value=25))
    assert build.score(bullet) > 20
    bounce = offer("item_ricochet", 304, percent_damage=-25)
    bounce["effects"].append(dict(key="bounce", value=1))
    build.stats.update(percent_damage=58)
    assert build.score(bounce) > 20
    build.stats["piercing"] = 1
    assert build.buy_priority(bounce, 310) == 0


def test_risky_damage_items_need_a_late_defensive_build(build):
    cap = offer("item_handcuffs", ranged_damage=8)
    cannon = offer("item_glass_cannon", percent_damage=25, armor=-3)
    assert build.score(cap) < 0 and build.score(cannon) < 0
    build.wave = 17
    build.hp = 70
    build.stats.update(armor=9, lifesteal=6)
    assert build.score(cap) > 20 and build.score(cannon) > 0
    build.stats["armor"] = 5
    assert build.score(cap) < 0 and build.score(cannon) < 0


def test_late_reroll_does_not_throw_away_a_strong_upgrade(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path)
    menu.stats.update(percent_damage=58, ranged_damage=22)
    choice = offer("upgrade_percent_damage_3", percent_damage=12)
    choice["tier"] = 2
    s = shop(dict(id="/Upgrade/ChooseButton", name="ChooseButton", choice=choice,
                  role="upgrade_choice", enabled=True),
             dict(id="/Upgrade/RerollButton", name="RerollButton", role="reroll", enabled=True),
             wave=18, cash=568)
    s["phase"] = "upgrade"
    assert menu.choose_trade(s)["role"] == "upgrade_choice"
    choice["effects"][0]["value"] = 5
    assert menu.choose_trade(s)["role"] == "reroll"


def test_native_end_of_wave_effects_visible_before_next_shop(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path)
    menu.stats.update(percent_damage=8, piercing=1)
    current = {f"stat_{key}": 0 for key in STATS}
    current.update(stat_percent_damage=11, stat_speed=17, stat_max_hp=36)
    s = shop()
    s["phase"] = "item_found"
    s["build"].update(character_id="character_well_rounded", stats=current)
    menu.choose_trade(s)
    menu.choose_trade(s)
    assert menu.hp == 36 and menu.stats["percent_damage"] == 11
    assert menu.stats["piercing"] == 1 and menu.stats["speed"] == 17
    # An older game build reported weapon range for all stats.
    for invalid in ({k: 450 for k in current}, {"stat_max_hp": 38}, dict(current, stat_speed=None)):
        s["build"]["stats"] = invalid
        menu.choose_trade(s)
        assert menu.hp == 36 and menu.stats["speed"] == 17


def test_early_guns_take_precedence_over_utility_and_keep_piercing(build):
    build.wave = 2
    build.guns = (1, 1, 1)
    assert build.buy_priority(offer("item_bag", 20), 60) == 0
    assert build.buy_priority(offer("weapon_smg_1", 26), 60) > 0
    bullet = offer("item_sharp_bullet", 32)
    bullet["effects"].append(dict(key="piercing", value=1))
    assert build.buy_priority(bullet, 60) > 0


def test_never_ban_or_buy_unaffordable(tmp_path):
    controller = D5Menu(tmp_path/"missing", tmp_path)
    gun = offer("weapon_smg_1", price=100)
    state = shop(shop_action(gun, button="BanButton"), shop_action(gun))
    assert controller.choose_trade(state)["role"] == "next_wave"
    state["ui"]["actions"].append(dict(name="LockButton", enabled=True, role="lock",
                                     id="/Shop/ShopItem0/TopButtonsContainer/LockButton"))
    assert controller.choose_trade(state)["role"] == "lock"
    gun["locked"] = True
    assert controller.choose_trade(state)["role"] == "next_wave"
    state["counters"]["materials"] = 100
    assert controller.choose_trade(state)["name"] == "BuyButton"


@pytest.mark.parametrize("wave,cash,ranged,armor,piercing,refresh", [
    (8, 85, 8, 2, 0, False),
    (10, 80, 10, 3, 0, True),
    (10, 80, 12, 3, 0, True),
    (10, 80, 12, 2, 1, True),
    (10, 80, 12, 3, 1, False),
    (10, 52, 10, 2, 0, False),
    (12, 80, 10, 2, 0, False),
])
def test_reserve_before_first_elite(tmp_path, wave, cash, ranged, armor, piercing, refresh):
    menu = D5Menu(tmp_path/"missing", tmp_path)
    menu.stats.update(ranged_damage=ranged, armor=armor, piercing=piercing)
    state = shop(dict(id="/Shop/RerollButton", name="RerollButton",
                      role="reroll", enabled=True), wave=wave, cash=cash)
    state["build"]["weapons"].append(dict(id="weapon_smg_2"))
    state["build"]["items"].append(dict(id="item_piggy_bank"))
    assert menu.choose_trade(state)["role"] == ("reroll" if refresh else "next_wave")


def test_validated_snapshot_never_writes(tmp_path):
    p = tmp_path / "run.json"
    raw = dict(current_wave=8, current_difficulty=5, current_zone=0, is_endless_run=False,
               is_coop_run=False, retries=0, enemy_scaling=dict(health=1, speed=1, damage=1),
               paid_reroll_count=[2], free_rerolls=[0], players_data=[dict(gold=20,
               current_character="character_well_rounded", current_level=12, max_health_end_of_wave=37,
               effects={effect_id("stat_armor"): 3}, weapons=[dict(my_id="weapon_smg_1")], items=[])])
    initial = json.dumps(dict(current_run_state=raw))
    p.write_text(initial)
    assert snapshot(p, 7) is None and snapshot(p, 8, 18) is None
    build = snapshot(p, 8, 20)
    assert build["stats"]["armor"] == 3
    validate(build)
    for bad in [dict(retries=1), dict(scaling={"speed": .8}), dict(difficulty=4),
                dict(endless=True), dict(coop=True), dict(weapons=[])]:
        with pytest.raises(RuntimeError):
            validate(dict(build, **bad))
    assert p.read_text() == initial
