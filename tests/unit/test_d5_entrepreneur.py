"""Entrepreneur gets no opening cash. Spend within a shop, lock when short."""
from collections import Counter

import pytest

from brotato_ai.ui.entrepreneur import ShotgunBuild
from v4.d5_loadout import (AXE, DEMON, ENTREPRENEUR, PISTOL, RANGER, SHOTGUN, WELL_ROUNDED,
                           check_opening, choices_for, starting_choice, valid_inventory)
from v4.d5_menu import D5Menu
from v4.verify_danger5 import native_rows


def offer(name, price=17, **effects):
    return dict(id=name, price=price, tier=0, affordable=True, locked=False,
                effects=[dict(key="stat_"+k, value=v) for k, v in effects.items()])


def test_shotgun_profile_and_zero_material_opening():
    expected = ("start", ENTREPRENEUR, SHOTGUN, "difficulty_5")
    assert choices_for(ENTREPRENEUR) == expected
    path = "/root/WeaponSelection/Inventories/Inventory1/@InventoryElement@7195"
    c = dict(button=True, enabled=True, item=SHOTGUN, path=path)
    assert starting_choice([c], 2, ENTREPRENEUR)["selection"] == SHOTGUN
    assert not starting_choice([c], 2, WELL_ROUNDED)
    check_opening(dict(character_id=ENTREPRENEUR, weapons=[dict(id=SHOTGUN[:-2])]), ENTREPRENEUR)
    with pytest.raises(ValueError):
        check_opening(dict(character_id=ENTREPRENEUR, weapons=[dict(id="weapon_smg")]), ENTREPRENEUR)
    assert valid_inventory(ENTREPRENEUR, [SHOTGUN, "weapon_double_barrel_shotgun_4"])
    assert not valid_inventory(ENTREPRENEUR, [SHOTGUN, "weapon_pistol_1"])
    assert not valid_inventory(WELL_ROUNDED, [SHOTGUN])
    log = ("--Run Data--\nWave: 1\nGold: 0\nLevel ups: 0\nDanger: 5\n"
           "Character: character_entrepreneur\nWeapons: weapon_double_barrel_shotgun_1, \n--Run Data end--")
    assert native_rows(log, ENTREPRENEUR)[0][0] == 1
    with pytest.raises(ValueError):
        native_rows(log.replace("Gold: 0", "Gold: 30"), ENTREPRENEUR)


def test_entrepreneur_values_harvest_early_and_firepower_late():
    d = ShotgunBuild(2, (1, 1), Counter(speed=3), Counter(), 13)
    harvest = offer("upgrade_harvesting_1", harvesting=5)
    damage = offer("upgrade_ranged_damage_1", ranged_damage=1)
    assert d.score(harvest) > d.score(damage)
    assert d.buy_priority(offer(SHOTGUN), 25) > 80
    assert d.buy_priority(offer("weapon_smg_1"), 50) == 0
    assert d.buy_priority(offer("item_piggy_bank"), 50) == 0
    d.wave = 18
    assert d.score(harvest) < d.score(damage)
    assert d.score(offer("upgrade_attack_speed_3", attack_speed=15)) > 15
    d.guns = (2, 2, 2, 3, 3, 4)
    assert d.buy_priority(offer(SHOTGUN), 100) == 0
    assert d.buy_priority(offer("weapon_double_barrel_shotgun_2"), 100) > 0
    assert d.buy_priority(offer("weapon_double_barrel_shotgun_4"), 100) == 0


def test_entrepreneur_protects_against_midgame_hordes():
    # Wave 7 offered an armor III and harvesting I at 18 HP and zero armor.
    build = ShotgunBuild(7, (1, 1, 1, 1, 1), Counter(harvesting=19, speed=8), Counter(), 18)
    harvest = offer("upgrade_harvesting_1", harvesting=5)
    assert build.score(offer("upgrade_armor_3", armor=3)) > build.score(harvest)
    assert build.score(offer("upgrade_max_hp_2", max_hp=6)) > build.score(harvest)
    assert build.score(offer("upgrade_attack_speed_2", attack_speed=10)) > build.score(harvest)
    assert build.score(offer("item_metal_plate", armor=2, percent_damage=-3)) >= 6
    build.wave = 8
    build.guns = (1, 1, 1, 1, 1, 3)
    assert build.buy_priority(offer("item_hunting_trophy", 74), 156) == 0
    assert build.buy_priority(offer("item_coffee", 30, attack_speed=10, percent_damage=-2), 156) > 0
    build.wave = 19
    assert build.buy_priority(offer("item_hunting_trophy", 74), 156) > 0


def test_lock_then_spend_last_materials(tmp_path):
    menu = D5Menu(tmp_path/"absent", tmp_path, character=ENTREPRENEUR)
    buy = dict(name="BuyButton", id="/root/Shop/ShopItem1/PanelContainer/BuyButton", enabled=False,
               role="buy", choice=dict(offer(SHOTGUN), affordable=False))
    lock = dict(name="LockButton", id="/root/Shop/ShopItem1/TopButtonsContainer/LockButton",
                role="lock", enabled=True)
    go = dict(name="GoButton", id="/root/Shop/GoButton", enabled=True, role="next_wave")
    reset = dict(name="RerollButton", id="/root/Shop/RerollButton", enabled=True, role="reroll")
    state = dict(phase="shop", wave=dict(number=1), counters=dict(materials=15),
                 build=dict(weapons=[dict(id=SHOTGUN)], items=[]),
                 ui=dict(actions=[buy, lock, go, reset]))
    assert menu.choose_trade(state)["role"] == "lock"
    buy["choice"]["locked"] = True
    assert menu.choose_trade(state)["role"] == "reroll"
    state["counters"]["materials"] = 0
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["counters"]["materials"] = 17
    buy["enabled"] = True
    buy["choice"]["affordable"] = True
    assert menu.choose_trade(state)["role"] == "buy"


def test_manual_character_check_keeps_other_players_in_control(tmp_path):
    menu = D5Menu(tmp_path/"absent", tmp_path, character=ENTREPRENEUR, from_weapon=True)
    assert menu.setup_offset == 2 and menu.auto_start
    assert not menu.restart
    with pytest.raises(ValueError, match="selection"):
        menu.next_setup_choice(selection(WELL_ROUNDED, SHOTGUN))


def selection(character, item, equipped=()):
    scene = "WeaponSelection" if item.startswith("weapon_") else "DifficultySelection"
    path = f"/root/{scene}/Inventories/Inventory1/@InventoryElement@721"
    cell = dict(button=True, enabled=True, path=path, item=item)
    return dict(phase="menu", scene=scene, ui=dict(opening=[cell]),
                build=dict(character_id=character, weapons=[dict(id=g) for g in equipped]))


@pytest.mark.parametrize("character,weapon,passive", [
    (DEMON, AXE, ()), (ENTREPRENEUR, SHOTGUN, ()), (WELL_ROUNDED, "weapon_smg_1", ()),
    (RANGER, "weapon_smg_1", (PISTOL,)),
])
def test_character_handoff_detects_only_supported_characters(tmp_path, character, weapon, passive):
    menu = D5Menu(tmp_path/"absent", tmp_path, pick_character=True)
    assert menu.next_setup_choice(selection("character_lucky", weapon)) is None
    assert menu.next_setup_choice(selection(character, "weapon_pistol_1")) is None
    assert menu.next_setup_choice(selection(character, "difficulty_5", [weapon])) is None
    action = menu.next_setup_choice(selection(character, weapon, passive))
    assert action["selection"] == weapon and menu.character == character
    menu.starts.append(action)
    assert not menu.next_setup_choice(selection(character, weapon))
    with pytest.raises(ValueError):
        menu.next_setup_choice(selection(character, "difficulty_5", ["weapon_knife_1"]))
    action = menu.next_setup_choice(selection(character, "difficulty_5", [weapon, *passive]))
    assert action["selection"] == "difficulty_5"
