"""Regression tests for the Demon and the native Ghost Axe inventory."""
from collections import Counter

import numpy as np
import pytest

from brotato_ai.control.trajectory import Orbit, avoid_contact, axe_boss_pass, axe_sweep, firing_lane, route_costs
from brotato_ai.domain.decisions import HazardRisk
from brotato_ai.ui.demon_axe import DemonBuild, NightmareDemonBuild, axe_tier
from brotato_ai.ui.smg_survival import STATS
from v4.d5_loadout import (AXE, DEMON, WELL_ROUNDED, check_opening, choices_for,
                           opening_health, starting_choice, valid_inventory)
from v4.d5_menu import D5Menu
from v4.verify_danger5 import native_rows


def offer(name=AXE, price=2, **changes):
    return dict(id=name, price=price, tier=0, affordable=True, locked=False,
                effects=[dict(key="stat_"+key, value=value) for key, value in changes.items()])


def test_select_correct_weapon_at_difficulty():
    assert choices_for(DEMON) == ("start", DEMON, AXE, "difficulty_5")
    assert opening_health(DEMON) == 10
    check_opening(dict(character_id=DEMON, weapons=[dict(id="weapon_ghost_axe")]), DEMON)
    with pytest.raises(ValueError):
        check_opening(dict(character_id=DEMON, weapons=[dict(id="weapon_ghost_flint")]), DEMON)
    path = "/root/WeaponSelection/Inventories/Inventory1/@InventoryElement@555"
    c = dict(button=True, enabled=True, item=AXE, path=path)
    assert starting_choice([c], 2, DEMON)["selection"] == AXE
    assert not starting_choice([c], 2, WELL_ROUNDED)
    assert not starting_choice([dict(c, item="weapon_ghost_scepter_1")], 2, DEMON)
    assert valid_inventory(DEMON, [AXE, "weapon_ghost_axe_4"])
    assert not valid_inventory(DEMON, [AXE]*7)
    assert not valid_inventory(DEMON, ["weapon_smg_1"])
    assert not valid_inventory(WELL_ROUNDED, [AXE])
    assert not valid_inventory(DEMON, [])
    assert axe_tier("weapon_ghost_axe_3") == 3
    assert axe_tier("weapon_ghost_flint_3") == 0
    log = ("--Run Data--\nWave: 1\nGold: 30\nLevel ups: 0\nDanger: 5\n"
           "Character: character_demon\nWeapons: weapon_ghost_axe_1, \n--Run Data end--")
    assert native_rows(log, DEMON)[0][0] == 1
    with pytest.raises(ValueError):
        native_rows(log)


def test_prefer_six_axes_and_damage_upgrades():
    d = DemonBuild(3, (1, 1), Counter(speed=4), Counter(), 10)
    assert d.buy_priority(offer(), 0) > 80
    assert d.buy_priority(offer("weapon_smg_1"), 99) == 0
    assert d.buy_priority(offer("weapon_ghost_flint_1"), 99) == 0
    assert d.score(offer("upgrade_melee_damage_1", melee_damage=2)) > d.score(
        offer("upgrade_ranged_damage_2", ranged_damage=2))
    assert d.score(offer("upgrade_attack_speed_2", attack_speed=10)) > 12
    d.guns = (1, 1, 1, 1, 1, 2)
    assert d.buy_priority(offer("weapon_ghost_axe_2"), 0) > 0
    assert d.buy_priority(offer("weapon_ghost_axe_3"), 0) == 0
    d.guns = (4,)*6
    assert d.buy_priority(offer("weapon_ghost_axe_4"), 120) == 0


def test_nightmare_preserves_early_health_after_filling_slots():
    d = NightmareDemonBuild(2, (1,) * 5, Counter(), Counter(), 5)
    assert d.buy_priority(offer(price=2), 0) > 0
    d.wave, d.guns, d.hp = 6, (1,) * 6, 12
    assert d.reserve == 20
    assert d.buy_priority(offer(price=2), 80) == 0
    assert d.buy_priority(offer("item_broken_mouth", price=3, max_hp=5), 80) > 0
    assert d.score(offer("upgrade_max_hp_1", max_hp=3)) > d.score(
        offer("upgrade_attack_speed_1", attack_speed=5))
    assert d.score(offer("item_handcuffs", max_hp=40)) < -500
    d.hp = 22
    assert d.buy_priority(offer(price=2), 80) > 0
    assert DemonBuild(6, d.guns, Counter(), Counter(), 12).buy_priority(offer(price=2), 80) > 0


@pytest.mark.parametrize("wave", [1, 2, 4, 8, 11, 14, 17, 19])
def test_demon_prices_and_reserves(wave):
    d = DemonBuild(wave, (1,)*6, Counter(), Counter(), 10)
    d.hp = d.reserve + 2
    assert d.buy_priority(offer(price=2), 0) > 0
    assert d.buy_priority(offer(price=3), 2000) == 0
    assert d.buy_priority(offer("item_coffee", attack_speed=10, max_hp=-2), 40) == 0
    d.hp = d.reserve
    assert d.buy_priority(offer("item_broken_mouth", max_hp=5, hp_regeneration=-1), 0) > 0
    assert d.buy_priority(offer("item_handcuffs", melee_damage=8), 200) == 0
    assert d.buy_priority(offer("item_broken_mouth", price=d.hp, max_hp=100), 500) == 0


def test_hp_and_materials_are_independent(tmp_path):
    menu = D5Menu(tmp_path/"absent", tmp_path, character=DEMON)
    raw = {"stat_"+key: 0 for key in STATS}
    raw["stat_max_hp"] = 9
    buy = dict(id="/root/Shop/ShopItem1/PanelContainer/BuyButton", name="BuyButton",
               role="buy", enabled=True, choice=offer())
    go = dict(id="/root/Shop/GoButton", name="GoButton", role="next_wave", enabled=True)
    state = dict(phase="shop", wave=dict(number=2), counters=dict(materials=0),
                 build=dict(weapons=[dict(id=AXE)], character_id=DEMON, stats=raw, items=[]),
                 ui=dict(actions=[buy, go]))
    assert menu.choose_trade(state)["role"] == "buy"
    state["counters"]["materials"] = 150
    raw["stat_max_hp"] = 4
    assert menu.choose_trade(state)["role"] == "next_wave"
    raw["stat_max_hp"] = 9
    buy["enabled"] = False
    assert menu.choose_trade(state)["role"] == "next_wave"


def battle():
    return dict(phase="combat", wave=dict(number=3), arena=dict(width=2048, height=1536),
                player=dict(position=dict(x=1000, y=780), radius=21, health=8, max_health=8),
                combat=dict(character_id=DEMON, melee_count=3, move_speed=300, weapon_range=200,
                            weapons=[dict(ready=True)]),
                enemies=[dict(position=dict(x=1350, y=780), velocity=dict(x=0, y=0))])


def test_axe_closes_to_swing_distance_without_crossing_a_warning():
    s = battle()
    assert np.argmin(axe_sweep(s, 0)) == 4
    risks = {i: HazardRisk() for i in range(9)}
    assert avoid_contact(s, risks, 0, orbit=Orbit()) == 4
    risks[4] = HazardRisk(indicator=1.)
    assert avoid_contact(s, risks, 0, orbit=Orbit()) != 4
    s["enemies"][0]["position"]["x"] = 1220
    inward = firing_lane(s, s["enemies"], (1000, 780), 1)
    assert inward[0] > 0
    s["combat"]["character_id"] = WELL_ROUNDED
    assert firing_lane(s, s["enemies"], (1000, 780), 1)[0] < 0


def test_axe_still_evades_a_close_bullet():
    s = battle()
    s["projectiles"] = [dict(position=dict(x=1120, y=780), velocity=dict(x=-390, y=0),
                             radius=17, hostile=True)]
    costs = route_costs(s)
    choice = avoid_contact(s, {i: HazardRisk() for i in range(9)}, 4, orbit=Orbit())
    assert costs[choice] < costs[4] and choice != 4


def test_direct_pass_only_when_clear_and_healthy():
    s = battle()
    enemy = s["enemies"][0]
    enemy["is_boss"] = True
    # Moving down would miss a slow boss to the right. Steer east if clear.
    penalty = np.ones(9)
    penalty[2] = .45
    penalty[4] = 0
    clear = np.zeros(9)
    assert axe_boss_pass(s, 2, clear, clear, penalty) == 4
    blocked = np.full(9, 2.)
    blocked[2] = 0
    assert axe_boss_pass(s, 2, blocked, clear, penalty) == 2
    assert axe_boss_pass(s, 2, clear, blocked, penalty) == 2
    enemy["velocity"]["x"] = -780
    assert axe_boss_pass(s, 2, clear, clear, penalty) == 2
    enemy["velocity"]["x"] = 0
    s["player"]["health"] = 3
    assert axe_boss_pass(s, 2, clear, clear, penalty) == 2


def test_boss_pass_respects_the_wall():
    s = battle()
    s["player"]["position"]["x"] = 1910
    s["enemies"][0].update(is_elite=True, position=dict(x=2040, y=520))
    zero = np.zeros(9)
    assert axe_boss_pass(s, 1, zero, zero, zero) == 1


def test_fists_can_close_the_gap_on_a_clear_but_short_pass():
    s = battle()
    s["combat"].update(character_id="character_brawler", weapon_range=115)
    boss = s["enemies"][0]
    boss.update(is_elite=True, radius=45)
    boss["position"]["x"] = 1130
    assert firing_lane(s, [boss], (1000, 780), 1)[0] > 0
    boss["radius"] = 90
    assert firing_lane(s, [boss], (1000, 780), 1)[0] < 0
    boss["radius"] = 45
    s["player"]["health"] = 3
    assert firing_lane(s, [boss], (1000, 780), 1)[0] < 0
