"""Danger 5 menu regressions with native actions and no dependency on a real save."""
import json
from collections import Counter

import pytest

from brotato_ai.ui.smg_survival import STATS, Build, reroll_fee, smg_tier, stat_changes
from v4.d5_menu import D5Menu, ShopReadingTime, effect_id, snapshot, starting_choice, validate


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


def test_last_shop_rolls_instead_of_paying_for_trophy_when_cash_cannot_help(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character="character_generalist", difficulty=5)
    trophy = dict(offer("item_hunting_trophy", 178), tier=2, effects=[
        dict(key="gold_on_crit_kill", value=33, custom_key="gold_on_crit_kill")])
    reroll = dict(id="/Shop/RerollButton", role="reroll", name="RerollButton", enabled=True)
    state = shop(shop_action(trophy), reroll, wave=19, cash=187)
    state["build"]["weapons"] = [dict(id="weapon_ghost_axe_2")]*3+[dict(id="weapon_ghost_scepter_3")]*3
    menu.stats.update(max_hp=74, armor=-7, crit_chance=22, attack_speed=101)
    menu.hp = 74
    assert menu.choose_trade(state)["role"] == "reroll"
    state["wave"]["number"] = 12
    assert menu.choose_trade(state)["choice"]["id"] == "item_hunting_trophy"
    state["wave"]["number"] = 19
    state["build"]["items"].append(dict(id="item_padding"))
    assert menu.choose_trade(state)["choice"]["id"] == "item_hunting_trophy"
    state["build"]["items"].append(dict(id="item_handcuffs"))
    state["build"]["hp_cap"] = 74
    assert menu.choose_trade(state)["role"] == "reroll"


def test_padding_materials_cannot_bypass_handcuffs_in_last_shop(tmp_path):
    from brotato_ai.ui.roster import RosterBuild
    char = "character_artificer"
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character=char, difficulty=5)
    gear = dict(weapons=[dict(id="weapon_shredder_3")]*6, hp_cap=21)
    def at(hp):
        return RosterBuild.from_state(char, 19, Counter(max_hp=hp), Counter(item_handcuffs=1), hp, gear)
    variable = dict(key="stat_max_hp", value=1, stat_scaled="materials", nb_stat_scaled=80,
                    text_key="EFFECT_GAIN_STAT_FOR_EVERY_STAT", custom_key="")
    card = offer("item_padding", 134, max_hp=3)
    card["effects"].append(variable)
    capped = at(31)
    assert menu.rate_trade(capped, card, 428) == 0
    assert menu.rate_trade(capped, card) < 0
    assert menu.rate_trade(capped, dict(card, effects=[variable]), 428) == 0
    assert at(19).capped_offer(card)["effects"] == [dict(key="stat_max_hp", value=2)]
    assert at(15).capped_offer(card) is card
    assert len(card["effects"]) == 2
    useful = dict(key="stat_attack_speed", value=10)
    assert capped.capped_offer(dict(card, effects=card["effects"]+[useful]))["effects"] == [useful]
    for unknown in [dict(variable, value=-1), dict(variable, nb_stat_scaled=0),
                    dict(variable, custom_key="custom"), dict(variable, stat_scaled="stat_speed")]:
        assert capped.capped_offer(dict(card, effects=[unknown]))["effects"] == [unknown]


def test_baby_skips_last_shop_scar_after_handcuffs(tmp_path):
    from brotato_ai.ui.roster import RosterBuild
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character="character_baby", difficulty=5)
    scar = dict(offer("item_scar", 68), effects=[dict(key="xp_gain", value=20),
                                               dict(key="stat_range", value=-8)])
    b = RosterBuild.from_state("character_baby", 19, Counter(max_hp=60, range=58),
                               Counter(item_handcuffs=1), 60,
                               dict(weapons=[dict(id="weapon_stick_1")]*23, hp_cap=37))
    assert menu.rate_trade(b, scar, 556) == 0.
    assert menu.rate_trade(b, scar) < 0
    b.wave = 4
    assert menu.rate_trade(b, scar, 100) > 0


def test_masochist_can_buy_coupon_before_fertilizer_without_risking_the_basket(tmp_path, monkeypatch):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character="character_masochist", difficulty=5)
    fertilizer = shop_action(offer("item_fertilizer", 30, harvesting=8, melee_damage=-1))
    coupon = shop_action(dict(offer("item_coupon", 30), effects=[dict(key="items_price", value=-5)]), index=1)
    state = shop(fertilizer, coupon, wave=6, cash=122)
    state["build"]["weapons"] = [dict(id="weapon_scissors_1")]*6
    scores = {"item_fertilizer": 32.07, "item_coupon": 17.96, "item_medal": 22.}
    monkeypatch.setattr(menu, "rate_trade", lambda b,c,cash: scores[c["id"]])
    def pick():
        return menu.choose_trade(state)["choice"]["id"]
    assert pick() == "item_coupon"
    state["counters"]["materials"] = 59
    assert pick() == "item_fertilizer"
    state["counters"]["materials"] = 60
    coupon["enabled"] = False
    assert pick() == "item_fertilizer"
    coupon["enabled"] = True
    scores["item_coupon"] = 0.
    assert pick() == "item_fertilizer"
    scores["item_coupon"] = 18.
    state["ui"]["actions"].append(shop_action(offer("item_medal", 20), index=2))
    assert pick() == "item_fertilizer"


def test_knight_holds_materials_for_reserved_weapon(tmp_path, monkeypatch):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_knight", difficulty=6)
    saved = dict(free=0, paid=0)
    monkeypatch.setattr(menu, "sync", lambda wave, cash: saved)
    locked = dict(offer("weapon_sword_2", 57), locked=True, affordable=False)
    reroll = dict(id="/Shop/RerollButton", role="reroll", name="RerollButton", enabled=True)
    state = shop(shop_action(locked, enabled=False), shop_action(offer("item_cute_monkey", 32), index=1),
                 reroll, wave=2, cash=37)
    state["build"]["weapons"] = [dict(id="weapon_sword_2")]
    assert menu.choose_trade(state)["role"] == "next_wave"
    saved["free"] = 1
    assert menu.choose_trade(state)["role"] == "reroll"
    saved["free"] = 0
    state["ui"]["actions"].append(shop_action(offer("weapon_spear_2", 35), index=2))
    assert menu.choose_trade(state)["choice"]["id"] == "weapon_spear_2"
    state["counters"]["materials"] = 58
    state["ui"]["actions"][0].update(enabled=True, choice=dict(locked, affordable=True))
    assert menu.choose_trade(state)["choice"]["id"] == "weapon_sword_2"


def test_release_a_zero_value_item_reservation_after_it_moves_slots(tmp_path, monkeypatch):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character="character_jack", difficulty=5)
    monkeypatch.setattr(menu, "rate_trade", lambda *args: 0.)
    target = dict(offer("item_white_flag", 51, harvesting=5), locked=True)
    control = dict(name="LockButton", role="lock", enabled=True, pressed=True,
                   id="/Shop/ShopItem0/TopButtonsContainer/LockButton")
    roll = dict(id="/Shop/RerollButton", role="reroll", name="RerollButton", enabled=True)
    state = shop(shop_action(target), control, roll, wave=7, cash=354)
    state["build"]["weapons"] = [dict(id="weapon_icicle_1")]*6
    assert menu.choose_trade(state)["role"] == "reroll"
    menu.locks.add((6, "/Shop/ShopItem2", target["id"]))
    decision = menu.choose_trade(state)
    assert decision["role"] == "lock" and decision["_policy_source"] == "release_offer"
    assert decision["_target"] == target["id"] and decision["id"] == control["id"]
    control["pressed"] = False
    assert menu.choose_trade(state)["role"] == "reroll"
    control["pressed"] = True
    menu.locks.add((7, "/Shop/ShopItem0", target["id"]))
    assert menu.choose_trade(state)["role"] == "reroll"
    target["id"] = "weapon_icicle_3"
    menu.locks.add((6, "/Shop/ShopItem1", target["id"]))
    assert menu.choose_trade(state)["role"] == "reroll"


def test_fisherman_can_take_one_discounted_bait_per_early_shop(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character="character_fisherman",
                  difficulty=5)
    bait = offer("item_bait", price=0)
    state = shop(shop_action(bait), wave=1, cash=0)
    state["build"]["weapons"] = [dict(id="weapon_spear_1")]
    menu.hp = 17
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["build"]["weapons"].append(dict(id="weapon_spear_1"))
    assert menu.choose_trade(state)["role"] == "buy"
    state["build"]["items"].append(dict(id="item_bait"))
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["wave"]["number"] = 2
    state["build"]["weapons"].append(dict(id="weapon_spear_1"))
    bait["price"] = 25
    state["counters"]["materials"] = 25
    assert menu.choose_trade(state)["role"] == "next_wave"
    bait["price"] = 1
    assert menu.choose_trade(state)["role"] == "buy"
    state["wave"]["number"] = 8
    state["build"]["weapons"] *= 2
    menu.hp = 35
    assert menu.choose_trade(state)["role"] == "next_wave"
    menu.stats["armor"] = 4
    assert menu.choose_trade(state)["role"] == "buy"
    state["wave"]["number"] = 11
    state["build"]["items"] = [dict(id="item_bait")] * 10
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["wave"]["number"] = 15
    menu.hp = 70
    state["build"]["items"] = []
    assert menu.choose_trade(state)["role"] == "next_wave"


def test_reserve_bait_until_ready(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character="character_lucky",
                  difficulty=5, objective="bait")
    bait = offer("item_bait")
    state = shop(shop_action(bait), dict(name="LockButton", enabled=True, role="lock",
                                        id="/Shop/ShopItem0/TopButtonsContainer/LockButton"),
                 wave=5, cash=28)
    state["build"]["weapons"] = [dict(id="weapon_stick_1")] * 6
    menu.hp = 20
    assert menu.choose_trade(state)["role"] == "next_wave"
    menu.hp = 26
    action = menu.choose_trade(state)
    assert action["role"] == "lock" and action["_target"] == "item_bait"
    bait["locked"] = True
    assert menu.choose_trade(state)["role"] == "next_wave"
    menu.hp = 28
    assert menu.choose_trade(state)["role"] == "buy"
    state["build"]["items"] = [dict(id="item_bait")] * 2
    assert menu.choose_trade(state)["role"] == "next_wave"


def test_farmer_can_spend_a_large_late_surplus_without_spending_padding(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, character="character_farmer")
    state = shop(dict(id="/Shop/RerollButton", role="reroll", name="RerollButton", enabled=True),
                 wave=16, cash=2133)
    state["build"]["weapons"] = [dict(id="weapon_pruner_3")] * 6
    menu._enter_shop(state)
    menu._shop_rerolls = 10
    assert menu.choose_trade(state)["role"] == "reroll"
    state["build"]["items"] = [dict(id="item_padding")]
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["build"]["items"].append(dict(id="item_handcuffs"))
    state["build"]["hp_cap"] = 42
    menu.hp = 56
    assert menu.choose_trade(state)["role"] == "reroll"
    state["build"]["items"] = []
    state["counters"]["materials"] = 350
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["counters"]["materials"] = 2133
    menu._shop_rerolls = 20
    assert menu.choose_trade(state)["role"] == "next_wave"


def test_live_shop_reading_time_is_bounded_and_never_applies_to_combat():
    reading = ShopReadingTime()
    a = shop(shop_action(offer("item_snail")))
    assert not reading.ready(a, 0)
    assert not reading.ready(a, .75)
    assert reading.ready(a, .9)
    assert not reading.ready(shop(shop_action(offer("item_tree"))), 1)
    assert reading.ready(dict(phase="combat"), 1)
    for i in range(12):
        reading.ready(shop(shop_action(offer(f"item_{i}"))), 2+i)
    assert reading.remaining == 0 and reading.ready(a, 16)
    assert not ShopReadingTime().ready(a, 16)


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


def test_chunky_takes_offered_health_and_only_searches_after_six_choppers(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, character="character_chunky",
                  new_profile=True, difficulty=5)
    def button(i, card):
        return dict(name="ChooseButton", id=f"/Upgrade/{i}/ChooseButton", role="upgrade_choice",
                    enabled=True, choice=card)
    hp = button(1, offer("upgrade_max_hp_1", max_hp=3))
    power = button(2, offer("upgrade_percent_damage_3", percent_damage=12))
    state = shop(power, hp, dict(id="/Upgrade/RerollButton", name="RerollButton",
                              role="reroll", enabled=True), wave=11, cash=350)
    state["phase"] = "upgrade"
    state["build"]["weapons"] = [dict(id="weapon_chopper_1")]*5
    assert menu.choose_trade(state)["id"] == hp["id"]
    hp["enabled"] = False
    assert menu.choose_trade(state)["id"] == power["id"]
    state["build"]["weapons"].append(dict(id="weapon_chopper_1"))
    assert menu.choose_trade(state)["role"] == "reroll"
    state["counters"]["materials"] = 18
    assert menu.choose_trade(state)["id"] == power["id"]
    state["counters"]["materials"] = 350
    menu.upgrade_rolls = 2
    assert menu.choose_trade(state)["id"] == power["id"]


def test_bull_checks_specific_early_upgrades_before_a_cheap_refresh(tmp_path):
    m = D5Menu(tmp_path/"missing", tmp_path, character="character_bull", difficulty=5,
               new_profile=True)
    m.stats.update(max_hp=57, armor=12, hp_regeneration=30, speed=4)
    m.hp = 57
    def choose(cash=151, wave=6, **change):
        choice = offer("upgrade_"+next(iter(change))+"_1", **change)
        s = shop(dict(id="/Upgrade/ChooseButton", name="ChooseButton", choice=choice,
                      role="upgrade_choice", enabled=True),
                 dict(id="/Upgrade/RerollButton", name="RerollButton", role="reroll", enabled=True),
                 wave=wave, cash=cash)
        s.update(phase="upgrade", build=dict(character_id=m.character, weapons=[], items=[]))
        return m.choose_trade(s)["role"]
    assert choose(armor=1) == "reroll"
    for change in (dict(armor=2), dict(hp_regeneration=2), dict(speed=3), dict(max_hp=6)):
        assert choose(**change) == "upgrade_choice"
    assert choose(cash=51, armor=1) == "upgrade_choice"
    m.upgrade_rolls = 1
    assert choose(armor=1) == "upgrade_choice"
    m.upgrade_rolls = 0
    m.stats["speed"] = 34
    assert choose(armor=1) == "upgrade_choice"
    m.stats["speed"], m.stats["hp_regeneration"] = 4, 50
    assert choose(armor=1) == "upgrade_choice"


def test_bull_prices_one_middle_refresh_against_a_percent_upgrade(tmp_path):
    m = D5Menu(tmp_path/"missing", tmp_path, character="character_bull", difficulty=5,
               new_profile=True)
    m.hp = 66
    m.stats.update(max_hp=66, armor=18, hp_regeneration=49.5, speed=4, dodge=16,
                   melee_damage=19, ranged_damage=-1, elemental_damage=6, percent_damage=14)
    power = offer("upgrade_percent_damage_3", percent_damage=12)
    power["tier"] = 2
    s = shop(dict(id="/Upgrade/ChooseButton", name="ChooseButton", choice=power,
                  role="upgrade_choice", enabled=True),
             dict(id="/Upgrade/RerollButton", name="RerollButton", role="reroll", enabled=True),
             wave=11, cash=256)
    s.update(phase="upgrade", build=dict(character_id=m.character, weapons=[], items=[]))
    assert m.choose_trade(s)["role"] == "reroll"
    m.upgrade_rolls = 1
    assert m.choose_trade(s)["role"] == "upgrade_choice"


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


def test_live_display_modifiers_take_precedence_over_raw_autosave(tmp_path, monkeypatch):
    menu = D5Menu(tmp_path/"missing", tmp_path)
    def snapshot(wave, cash):
        menu.stats = Counter(ranged_damage=14, piercing=1, level=13)
        return dict(free=0, paid=1)
    monkeypatch.setattr(menu, "sync", snapshot)
    current = {f"stat_{key}": 0 for key in STATS}
    current.update(stat_max_hp=27, stat_ranged_damage=21)
    s = shop()
    s["build"].update(character_id="character_well_rounded", stats=current)
    menu.choose_trade(s)
    assert menu.stats["ranged_damage"] == 14
    s["build"]["native_stats"] = True
    menu.choose_trade(s)
    assert menu.stats["ranged_damage"] == 21 and menu.hp == 27
    assert menu.stats["piercing"] == 1 and menu.stats["level"] == 13


def test_early_guns_take_precedence_over_utility_and_keep_piercing(build):
    build.wave = 2
    build.guns = (1, 1, 1)
    assert build.buy_priority(offer("item_bag", 20), 60) == 0
    assert build.buy_priority(offer("weapon_smg_1", 26), 60) > 0
    bullet = offer("item_sharp_bullet", 32)
    bullet["effects"].append(dict(key="piercing", value=1))
    assert build.buy_priority(bullet, 60) > 0


def test_streamer_holds_sixth_wrench_until_one_credit_recovers_cap(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    wrench = offer("weapon_wrench_1", 76)
    lock = dict(name="LockButton", enabled=True, role="lock", pressed=False,
                id="/Shop/ShopItem0/TopButtonsContainer/LockButton")
    roll = dict(id="/Shop/RerollButton", role="reroll", name="RerollButton", enabled=True)
    # 885 - 76 + 24 = 833. One more material restores the 834 cap.
    state = shop(shop_action(wrench), lock, roll, wave=10, cash=885)
    state["build"]["weapons"] = [dict(id="weapon_wrench_1")]*5
    decision = menu.choose_trade(state)
    assert decision["role"] == "lock" and decision["_target"] == wrench["id"]
    wrench["locked"] = lock["pressed"] = True
    assert menu.choose_trade(state)["role"] == "reroll"
    for cash in (886, 909, 910):
        state["counters"]["materials"] = cash
        assert menu.choose_trade(state)["role"] == "buy"
    state["wave"]["number"] = 19
    state["counters"]["materials"] = 76
    assert menu.choose_trade(state)["role"] == "buy"


def test_streamer_compares_interest_with_observed_rhino_burst(tmp_path, monkeypatch):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    acid = offer("item_acid", 140, max_hp=8, dodge=-2)
    held = dict(offer("item_tyler", 83), tags=["structure"], locked=True)
    wrench = dict(offer("weapon_wrench_1", 47), locked=True)
    state = shop(shop_action(held), shop_action(wrench, index=1), shop_action(acid, index=2),
                 wave=10, cash=843)
    state["build"]["weapons"] = [dict(id="weapon_wrench_1")]*6
    menu.hp = menu.stats["max_hp"] = 22
    menu.stats.update(dodge=9, speed=6, engineering=7)
    data = dict(free=0, paid=0, elite_waves=[11, 14], hordes=[])
    monkeypatch.setattr(menu, "sync", lambda wave, cash: data)
    choice = menu.choose_trade(state)
    assert choice["choice"]["id"] == "item_acid"
    assert choice["_policy_source"] == "streamer_investment"
    # Disabled, too expensive, healthy or an ordinary wave.
    state["ui"]["actions"][2]["enabled"] = False
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["ui"]["actions"][2]["enabled"] = True
    acid["price"] = 355
    assert menu.choose_trade(state)["role"] == "next_wave"
    acid["price"] = 140
    menu.hp = menu.stats["max_hp"] = 29
    assert menu.choose_trade(state)["role"] == "next_wave"
    menu.hp = menu.stats["max_hp"] = 22
    data["elite_waves"] = [14]
    assert menu.choose_trade(state)["role"] == "next_wave"


def test_streamer_five_wrenches_and_one_basic_turret_cross_the_same_threshold(tmp_path, monkeypatch):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    turret = offer("item_turret", 56)
    state = shop(shop_action(turret), wave=11, cash=843)
    state["build"]["weapons"] = [dict(id="weapon_wrench_1")]*5
    state["build"]["items"] = [dict(id="item_improved_tools", tags=["structure"])]
    menu.hp = menu.stats["max_hp"] = 28
    monkeypatch.setattr(menu, "sync", lambda wave, cash: dict(free=0, paid=0, elite_waves=[12]))
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["build"]["items"].append(dict(id="item_turret"))
    # At 12 armor the three hits cost 30. At 14 they cost 27.
    assert menu.choose_trade(state)["_policy_source"] == "streamer_investment"
    state["build"]["items"].append(dict(id="item_turret"))
    assert menu.choose_trade(state)["role"] == "next_wave"


@pytest.mark.parametrize("sixth", ["item_turret", "weapon_wrench_1"])
def test_streamer_counts_sixth_turret_at_purchase_time(tmp_path, sixth):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    menu.hp = menu.stats["max_hp"] = 23
    state = shop(shop_action(offer(sixth, 31)), wave=8, cash=486)
    state["build"]["weapons"] = [dict(id="weapon_wrench_1")]*5
    assert menu.choose_trade(state)["_policy_source"] == "streamer_investment"
    state["ui"]["actions"][0]["enabled"] = False
    assert menu.choose_trade(state)["role"] == "next_wave"


def test_streamer_can_search_before_the_cap_and_invest_early(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    menu.hp = menu.stats["max_hp"] = 21
    roll = dict(id="/Shop/RerollButton", role="reroll", name="RerollButton", enabled=True)
    lock = dict(name="LockButton", enabled=True, role="lock", pressed=False,
                id="/Shop/ShopItem0/TopButtonsContainer/LockButton")
    state = shop(shop_action(offer("item_cute_monkey", 46)), lock, roll, wave=6, cash=226)
    state["build"]["weapons"] = [dict(id="weapon_wrench_1")]*5
    assert menu.choose_trade(state)["role"] == "reroll"
    state["counters"]["materials"] = 220
    menu._shop_rerolls = 1
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["ui"]["actions"][0]["choice"] = offer("item_turret", 27)
    assert menu.choose_trade(state)["_policy_source"] == "streamer_investment"
    state["ui"]["actions"][0]["choice"] = offer("item_cake", 32, max_hp=3, percent_damage=-1)
    # The ordinary price check rejects the Cake at 220. The next
    # real shop offered it for 32 with a 355 balance.
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["wave"]["number"] = 7
    state["counters"]["materials"] = 355
    assert menu.choose_trade(state)["_policy_source"] == "streamer_investment"


def test_streamer_constrains_structure_spending_to_entry_balance(tmp_path):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    held = dict(offer("item_tyler", 83), tags=["structure"], locked=True)
    state = shop(shop_action(held), wave=7, cash=340)
    state["build"]["weapons"] = [dict(id="weapon_wrench_1")]*6
    menu.hp = menu.stats["max_hp"] = 19
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["wave"]["number"] = 8
    state["counters"]["materials"] = 455
    assert menu.choose_trade(state)["choice"]["id"] == held["id"]
    state["counters"]["materials"] = 372
    state["ui"]["actions"][0]["choice"] = dict(offer("item_turret", 37), tags=["structure"])
    assert menu.choose_trade(state)["role"] == "next_wave"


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
    assert build["bag_after_wave"] is None and build["total_bonus_gold"] is None
    assert build["weapon_knockback"] == [None] and build["character_counter"] is None
    validate(build)
    for bad in [dict(retries=1), dict(scaling={"speed": .8}), dict(difficulty=4),
                dict(endless=True), dict(coop=True), dict(weapons=[])]:
        with pytest.raises(RuntimeError):
            validate(dict(build, **bad))
    assert p.read_text() == initial
    raw["elites_spawn"] = [[11, 1, 5381], [15, 0, 43], [18, 0, 65]]
    raw.update(bonus_gold=0, total_bonus_gold=112)
    raw["players_data"][0]["weapons"][0]["stats"] = dict(knockback=2)
    raw["tracked_item_effects"] = [{effect_id("character_well_rounded"): [50, 4]}]
    p.write_text(json.dumps(dict(current_run_state=raw)))
    assert snapshot(p, 8)["character_counter"] is None
    raw["players_data"][0]["items"] = [dict(my_id="item_lootworm"), dict(my_id="item_coupon")]
    raw["tracked_item_effects"] = [{effect_id("character_well_rounded"): 74,
                                    effect_id("item_lootworm"): 0, effect_id("item_cake"): 8}]
    raw["challenges_completed_this_run"] = [int(effect_id("chal_dying"))]
    p.write_text(json.dumps(dict(current_run_state=raw)))
    menu = D5Menu(p, tmp_path, new_profile=True, difficulty=5, objective="negative_regen")
    menu.sync(8, 20)
    menu.sync(8, 20)
    measured = json.loads((tmp_path/"encounters.jsonl").read_bytes())
    assert (measured["bag_after_wave"], measured["total_bonus_gold"]) == (0, 112)
    assert (measured["weapon_knockback"], measured["character_counter"]) == ([2], 74)
    assert measured["item_counters"] == {"item_lootworm": 0}
    assert measured["unpriced"] == ["weapon_smg_1"] and measured["gear_cells"] == []
    assert measured["elite_waves"] == [15, 18] and measured["elites_killed"] == 0
    assert menu.objective is None and menu.hordes == [11]


def test_horde_preparation_only_rewards_valid_choices_close_to_a_horde(tmp_path, build):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, difficulty=5)
    speed = offer("upgrade_speed_3", speed=9)
    build.stats["speed"] = 21
    normal = menu.rate_trade(build, speed)
    assert normal == build.score(speed)
    menu.hordes = [11]
    assert menu.rate_trade(build, speed) > normal
    assert menu.rate_trade(build, offer("item_bait"), 50) == 0
    build.stats["speed"] = 36
    assert menu.rate_trade(build, speed) == build.score(speed)
    build.stats["speed"] = 21
    build.wave = 11
    assert menu.rate_trade(build, speed) == build.score(speed)


@pytest.mark.parametrize("entry,cash,price,expected", [
    (99, 99, 30, "buy"),       # 99 and 69 both pay two
    (99, 99, 33, "next_wave"), # 66 pays one
    (99, 69, 30, "next_wave"), # no second dip
    (50, 50, 30, "next_wave"), # retain half even at minimum payout
])
def test_streamer_sling_promotion_keeps_entry_credit(tmp_path, entry, cash, price, expected):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    menu.shop_wallets[6] = entry
    state = shop(shop_action(offer("weapon_slingshot_1", price)), wave=6, cash=cash)
    state["build"]["weapons"] = [dict(id="weapon_slingshot_1")]*6
    assert menu.choose_trade(state)["role"] == expected


@pytest.mark.parametrize("cash,expected", [(19, "next_wave"), (40, "next_wave"), (41, "buy")])
def test_streamer_coupon_reserves_next_sling(tmp_path, cash, expected):
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True,
                  character="character_streamer", difficulty=5)
    state = shop(shop_action(offer("item_coupon", 17)), wave=2, cash=cash)
    state["build"]["weapons"] = [dict(id="weapon_slingshot_1")]*3
    assert menu.choose_trade(state)["role"] == expected
