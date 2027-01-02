"""Native roster selections, movement, reporting and safe series transitions."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from brotato_ai.control.trajectory import melee_loadout, safe_stop
from brotato_ai.domain.decisions import HazardRisk
from brotato_ai.ui.roster import PROFILES, RosterBuild, main_stat, preferred
from v4.d5_loadout import LABEL, RANGER, native_choice, valid_inventory
from v4.d5_menu import D5Menu
from v4.d5_scoreboard import ROSTER, render
from v4.d5_series import check_display, return_action
from v4.verify_danger5 import native_rows, roster_opening


def cell(scene, item):
    path = ("/root/TitleScreen/Menus/MainMenu/X/ButtonsLeft/StartButton" if scene == "TitleScreen"
            else f"/root/{scene}/Inventories/Inventory1/@InventoryElement@71")
    return dict(path=path, button=True, enabled=True, item=item)


def opening(cid, guns):
    picks = ["start", cid, *guns, "difficulty_5"]
    steps = [0, 1]+[2]*len(guns)+[3]
    selections = []
    for step, value in zip(steps, picks):
        scene = ("TitleScreen", "CharacterSelection", "WeaponSelection", "DifficultySelection")[step]
        selections.append(native_choice([cell(scene, value)], step, value))
    return dict(selections=selections, start_ui=picks, player=dict(health=10, max_health=10),
                difficulty_build=dict(character_id=cid, weapons=[dict(id=g) for g in guns]),
                combat=dict(character_id=cid, weapons=[dict(id=g[:-2]) for g in guns]),
                wave=dict(number=1, time_left=19.85, duration=20))


@pytest.mark.parametrize("cid", PROFILES)
def test_roster_opening_matches_native_buttons_and_game(cid, tmp_path):
    plan = PROFILES[cid]
    choices = [f"weapon_{base}_1" for base in plan.families]
    guns = choices[:1]
    start = opening(cid, guns)
    assert roster_opening(cid, dict(auto_start=True, restart=False), start) == guns
    menu = D5Menu(tmp_path/"run", tmp_path, character=cid, auto_start=True)
    for step in start["selections"]:
        scene = step["path"].split("/")[2]
        options = choices if scene == "WeaponSelection" else [step["selection"]]
        state = dict(scene=scene, phase="menu", build=dict(character_id=cid),
                     ui=dict(opening=[cell(scene, o) for o in options]))
        assert menu.next_setup_choice(state) == step
        menu.starts.append(step)
    line = (f"--Run Data--\nWave: 1\nLevel ups: 0\nGold: 30\nDanger: 5\nCharacter: {cid}\n"
            f"Weapons: {', '.join(guns)}\n--Run Data end--")
    assert native_rows(line, cid, equipment=guns, materials=30)[0][0] == 1
    with pytest.raises(ValueError):
        native_rows(line.replace("Danger: 5", "Danger: 4"), cid, equipment=guns, materials=30)
    start["combat"]["character_id"] = RANGER
    with pytest.raises(ValueError):
        roster_opening(cid, dict(auto_start=True, restart=False), start)


def test_ranger_extra_weapon_only_on_live_offer(tmp_path):
    smg = "weapon_smg_1"
    menu = D5Menu(tmp_path/"run", tmp_path, character=RANGER, auto_start=True)
    start = opening(RANGER, [smg, smg])
    menu.starts = start["selections"][:3]
    s = dict(scene="WeaponSelection", build=dict(character_id=RANGER),
             ui=dict(opening=[cell("WeaponSelection", smg)]))
    assert menu.next_setup_choice(s) is None
    s["build"]["items"] = [dict(effects=[dict(key="extra_starting_weapon_choices", value=1)])]
    assert menu.next_setup_choice(s)["selection"] == smg
    assert roster_opening(RANGER, dict(auto_start=True, restart=False), start) == [smg, smg]
    s["ui"]["opening"][0]["enabled"] = False
    assert menu.next_setup_choice(s) is None


def test_heterogeneous_native_loadouts():
    assert len(LABEL) == 50 and len(ROSTER) == 47
    assert preferred("character_generalist", ["weapon_smg_1", "weapon_stick_1"],
                     ["weapon_smg_1"]) == "weapon_stick_1"
    assert preferred("character_mage", ["item_fake", "weapon_ice_1"]) == "weapon_ice_1"
    assert valid_inventory("character_bull", [])
    assert not valid_inventory("character_bull", ["weapon_smg_1"])
    assert valid_inventory("character_multitasker", ["weapon_stick_1"]*12)
    assert not valid_inventory("character_one_arm", ["weapon_smg_1"]*2)
    assert not valid_inventory("character_brawler", ["item_dagger_1"])
    assert not valid_inventory("character_brawler", ["weapon_fist_5"])


def test_stat_adaptation_and_slot_limit():
    build = RosterBuild.from_state("character_brawler", 6, Counter(), Counter(), 19,
                                   dict(weapons=[dict(id="weapon_fist_1")]*6))
    def stat(key, value):
        return dict(id="upgrade_"+key, effects=[dict(key="stat_"+key, value=value)])
    assert build.score(stat("melee_damage", 4)) > build.score(stat("ranged_damage", 2))
    assert build.score(dict(id="weapon_fist_1")) > 0
    assert build.score(dict(id="weapon_fist_2")) < 0
    eng = RosterBuild.from_state("character_engineer", 7, Counter(), Counter(), 22,
                                dict(weapons=[dict(id="weapon_wrench_1")]))
    assert eng.score(stat("engineering", 3)) > eng.score(stat("ranged_damage", 2))
    assert eng.score(dict(id="item_turret")) > 20


def test_vampire_preserves_primitive_health_and_full_health_stick_damage():
    c = "character_vampire"
    assert preferred(c, ["weapon_sharp_tooth_1", "weapon_stick_1"]) == "weapon_stick_1"
    build = RosterBuild.from_state(c, 4, Counter(percent_damage=-60), Counter(), 15,
                                  dict(weapons=[dict(id="weapon_stick_1")]*4))
    assert build.score(dict(id="weapon_stick_1")) > 0 > build.score(dict(id="weapon_scissors_2"))


def test_ice_cube_needs_an_elemental_hit_not_a_positive_stat():
    weapons = ["weapon_double_barrel_shotgun_1"] * 5 + ["weapon_shredder_1"]
    ice = dict(id="item_ice_cube", price=93, effects=[dict(
        key="stat_elemental_damage", custom_key="enemy_percent_damage_taken", value=10)])
    def build(names):
        return RosterBuild.from_state("character_masochist", 9, Counter(elemental_damage=5),
                                      Counter(), 31, dict(weapons=[dict(id=w) for w in names]))
    assert build(weapons).buy_priority(ice, 107) == 0
    assert build(weapons).score(ice) == 0
    assert build(["weapon_taser_1"]*6).buy_priority(ice, 107) > 0
    assert build(["weapon_taser_1"]*6).score(ice) > build(weapons[:-1]+["weapon_taser_1"]).score(ice)


def test_lucky_stacks_sticks_and_prioritizes_recovery_from_slow_start():
    character = "character_lucky"
    stick = "weapon_stick_1"
    assert preferred(character, ["weapon_slingshot_1", stick]) == stick
    stats = Counter(attack_speed=-35, speed=6, luck=100)
    def build(n):
        return RosterBuild.from_state(character, 6, stats, Counter(), 32,
                                      dict(weapons=[dict(id=stick)] * n))
    def change(key, value):
        return dict(id="upgrade_"+key, effects=[dict(key="stat_"+key, value=value)])
    assert build(4).score(dict(id=stick)) > 0 > build(4).score(dict(id="weapon_spear_1"))
    full = build(6)
    speed = change("attack_speed", 10)
    melee = change("melee_damage", 4)
    assert full.score(speed) > full.score(melee) > 0
    assert full.score(melee) < build(1).score(melee)
    assert full.score(dict(id="item_cyberball")) > 30


def test_cyborg_equips_both_halves_and_keeps_buying_ranged_scaling():
    def cyborg(n_guns, n_tools, wave=4):
        ids = ["weapon_minigun_3"] + ["weapon_smg_1"]*(n_guns-1) + ["weapon_wrench_1"]*n_tools
        return RosterBuild.from_state("character_cyborg", wave, Counter(), Counter(), 38,
                                      dict(weapons=[dict(id=w) for w in ids]))
    wrench, gun = dict(id="weapon_wrench_1"), dict(id="weapon_smg_1")
    assert preferred("character_cyborg", [gun["id"], wrench["id"]]) == wrench["id"]
    assert cyborg(1, 0).score(wrench) > cyborg(1, 0).score(gun)
    assert cyborg(1, 2).score(wrench) < cyborg(1, 2).score(gun)
    assert cyborg(5, 0).score(gun) < 0 < cyborg(5, 0, 7).score(gun)
    build = cyborg(2, 4)
    assert main_stat(build.character, build.weapons) == "ranged_damage"
    assert build.score(dict(effects=[dict(key="stat_ranged_damage", value=1)])) > 10
    assert build.score(dict(effects=[dict(key="stat_melee_damage", value=10)])) == 0
    assert cyborg(1, 0).score(dict(id="item_turret")) > build.score(dict(id="item_turret")) > 0


def test_stick_stacks_reserve_slots_but_can_recover_from_dry_shops():
    def wildling(wave, count):
        return RosterBuild.from_state("character_wildling", wave, Counter(), Counter(), 43,
                                      dict(weapons=[dict(id="weapon_stick_1")]*count))
    spear = dict(id="weapon_spear_1")
    assert wildling(7, 3).score(spear) < 0
    assert wildling(8, 3).score(spear) > 0
    assert wildling(8, 5).score(spear) < 0
    assert wildling(8, 5).score(dict(id="weapon_stick_1")) > 0
    assert wildling(12, 5).score(spear) > 0
    assert wildling(9, 5).score(dict(id="weapon_stick_2")) > 0
    full = RosterBuild.from_state("character_wildling", 12, Counter(), Counter(), 44,
                                   dict(weapons=[dict(id="weapon_stick_2")]*6))
    assert full.buy_priority(dict(id="weapon_stick_2", price=55), 200) == 0


def test_reach_helps_short_melee_until_a_buffer_is_built():
    def value(current, change, weapon="stick"):
        build = RosterBuild.from_state("character_wildling", 9, Counter(range=current), Counter(), 43,
                                       dict(weapons=[dict(id=f"weapon_{weapon}_1")]*6))
        return build.score(dict(id="upgrade_range_2", effects=[dict(key="stat_range", value=change)]))
    assert value(-39, 30, "fist") > value(-39, 30) > 12
    assert value(0, 30) > value(30, 30) > value(70, 30)
    assert value(5, -30, "fist") < value(5, -30) < value(90, -30)


def test_character_damage_from_speed_and_lifesteal():
    def score(character, weapon, stat, delta):
        build = RosterBuild.from_state("character_"+character, 9, Counter(speed=40, lifesteal=10),
                                       Counter(), 42, dict(weapons=[dict(id=f"weapon_{weapon}_1")]*6))
        return build.score(dict(id="upgrade_"+stat, effects=[dict(key="stat_"+stat, value=delta)]))
    assert score("speedy", "jousting_lance", "speed", 6) > score("speedy", "stick", "speed", 6) > 15
    assert score("vampire", "sharp_tooth", "lifesteal", 3) > score("vampire", "scissors", "lifesteal", 3)
    assert score("knight", "sword", "armor", 2) > score("gladiator", "sword", "armor", 2)


def test_lich_prices_effective_changes_and_prioritizes_speed_over_more_health():
    stats = Counter(ranged_damage=5.5, attack_speed=38, speed=13, lifesteal=12, hp_regeneration=10)
    guns = dict(weapons=[dict(id="weapon_smg_2")]*6)
    lich = RosterBuild.from_state("character_lich", 12, stats, Counter(), 95, guns)
    plain = RosterBuild.from_state("character_mutant", 12, stats, Counter(), 95, guns)

    def offer(stat, n):
        return dict(id="upgrade_"+stat, effects=[dict(key="stat_"+stat, value=n)])

    for stat, delta in (("ranged_damage", 3), ("ranged_damage", -1), ("percent_damage", -5)):
        choice = offer(stat, delta)
        assert lich.score(choice) == pytest.approx(plain.score(offer(stat, delta / 2)))
        assert choice["effects"][0]["value"] == delta
    assert lich.score(offer("attack_speed", 10)) == plain.score(offer("attack_speed", 10))
    assert lich.score(offer("speed", 6)) > lich.score(offer("max_hp", 9)) > 0
    assert lich.buy_priority(dict(id="item_alien_eyes", price=110), 140) > 0
    assert lich.buy_priority(dict(id="item_cute_monkey", price=50,
                                  effects=[dict(key="stat_ranged_damage", value=-1)]), 140) > 0


def test_lich_needs_recovery_and_guns_for_a_single_healing_trigger():
    guns = dict(weapons=[dict(id="weapon_smg_1")]*4)
    stats = Counter(lifesteal=10, hp_regeneration=10)
    b = RosterBuild.from_state("character_lich", 7, stats, Counter(), 27, guns)
    item = dict(id="item_blood_donation", effects=[dict(key="lose_hp_per_second", value=1)])
    assert b.score(item) > 0
    b.items["item_bloody_hand"] = 1
    assert b.score(item) < 0
    b.items.clear()
    for key in ("hp_regeneration", "lifesteal"):
        stats[key] = 6
        assert b.score(item) < 0
        stats[key] = 10
    b.hp = 12
    assert b.score(item) < 0
    b.hp = 30
    b.weapons = b.weapons[:3]
    assert b.score(item) < 0


def test_sick_picks_escape_speed_after_enough_healing():
    stats = Counter(hp_regeneration=-101, lifesteal=34, speed=18)
    build = RosterBuild.from_state("character_sick", 9, stats, Counter(), 46,
                                   dict(weapons=[dict(id="weapon_smg_2")]*6))

    def offer(stat, n):
        return dict(id="upgrade_"+stat, effects=[dict(key="stat_"+stat, value=n)])

    regen = offer("hp_regeneration", 4)
    assert build.score(regen) == 0
    assert regen["effects"] == [dict(key="stat_hp_regeneration", value=4)]
    leech = offer("lifesteal", 2)
    base = build.score(leech)
    assert build.score(offer("speed", 3)) > base > 0
    stats["lifesteal"] = 20
    assert build.score(leech) > base
    stats["hp_regeneration"] = -2
    assert build.score(regen) > 0


@pytest.mark.parametrize("name", ["character_mutant", "character_sick"])
def test_prepare_ranged_roster_for_known_horde(tmp_path, name):
    menu = D5Menu(tmp_path/"run", tmp_path, character=name, new_profile=True, difficulty=5)
    build = RosterBuild.from_state(name, 10, Counter(speed=20), Counter(), 45,
                                   dict(weapons=[dict(id="weapon_smg_1")]*6))
    speed = dict(id="upgrade_speed_2", effects=[dict(key="stat_speed", value=6)])
    baseline = menu.rate_trade(build, speed)
    menu.hordes = [17]
    assert menu.rate_trade(build, speed) == baseline
    menu.hordes = [12]
    assert menu.rate_trade(build, speed) > baseline
    assert menu.rate_trade(build, dict(id="item_bait", price=60), 100) == 0


def test_renegade_combat_damage_counts_distinct_common_items_only():
    stats = Counter(percent_damage=-79)
    owned = [dict(id="item_" + key, tier=0) for key in
             ("butterfly", "coffee", "snake", "injection", "duct_tape", "fresh_meat", "coffee")]
    owned.extend([dict(id="character_renegade", tier=0), dict(id="item_padding", tier=1)])
    build = RosterBuild.from_state("character_renegade", 5, stats, Counter(i["id"] for i in owned),
                                   17, dict(items=owned, weapons=[dict(id="weapon_smg_1")] * 5))
    assert build.stats["percent_damage"] == -67
    assert stats["percent_damage"] == -79


def test_renegade_values_each_common_item_once_and_preserves_native_offer():
    guns = dict(weapons=[dict(id="weapon_smg_1")] * 6)
    build = RosterBuild.from_state("character_renegade", 6, Counter(percent_damage=-80),
                                   Counter(), 30, guns)
    item = dict(id="item_dynamite", tier=0, price=35, effects=[])
    first = build.score(item)
    assert first > 10 and build.buy_priority(item, 50) > 0
    assert build.score(dict(item, tier=1)) == build.score(dict(item, id="upgrade_test")) == 0
    assert build.score(dict(item, id="item_bait")) < 0
    build.stats["percent_damage"] = -60
    assert build.score(item) == pytest.approx(first / 2)
    build.items[item["id"]] += 1
    assert build.score(item) == build.buy_priority(item, 50) == 0
    assert item["effects"] == []
    damage = dict(id="upgrade_percent_damage_2", effects=[dict(key="stat_percent_damage", value=10)])
    assert build.score(damage) == pytest.approx(first / 2)
    assert damage["effects"][0]["value"] == 10


def test_knight_prices_stat_changes_including_bonus_melee():
    def build(character):
        return RosterBuild.from_state("character_" + character, 6, Counter(armor=5),
                                      Counter(), 30, dict(weapons=[dict(id="weapon_sword_2")]*6))
    def offer(stat, n):
        return dict(id="upgrade_"+stat, effects=[dict(key="stat_"+stat, value=n)])
    knight, other = build("knight"), build("gladiator")
    armor = offer("armor", 2)
    harvest = offer("harvesting", 10)
    attack = offer("attack_speed", 10)
    assert knight.score(armor) > knight.score(offer("melee_damage", 4))
    assert knight.score(harvest) == pytest.approx(other.score(harvest)*.2)
    assert knight.score(attack) == pytest.approx(other.score(attack)*.5)
    assert knight.score(offer("armor", -1)) < other.score(offer("armor", -1))
    assert harvest["effects"][0]["value"] == attack["effects"][0]["value"] == 10


def test_stop_to_fire_only_in_a_safe_lane(reference_risk):
    risks = {i: HazardRisk() for i in range(9)}
    state = dict(player=dict(position=dict(x=0, y=0)), combat=dict(character_id="character_soldier"),
                 enemies=[dict(position=dict(x=200, y=30))])
    assert safe_stop(state, risks, np.zeros((9, 9)))
    assert not safe_stop(state, risks, np.ones((9, 9)))
    state["attack_indicators"] = [dict(active=True)]
    assert not safe_stop(state, risks, None)
    assert melee_loadout(dict(combat=dict(character_id="character_brawler", melee_count=2)))
    assert not melee_loadout(dict(combat=dict(character_id="character_pacifist", melee_count=6)))


def test_bull_uses_one_explosion_trigger_with_sufficient_recovery():
    bull = RosterBuild.from_state("character_bull", 8, Counter(hp_regeneration=6), Counter(), 36, {})
    blood = dict(id="item_blood_donation", effects=[dict(key="lose_hp_per_second", value=1)])
    assert bull.score(blood) < 0
    bull.stats["hp_regeneration"] = 16
    assert bull.score(blood) > 0
    bull.items["item_blood_donation"] = 1
    assert bull.score(blood) < 0
    assert bull.score(dict(id="item_blood_bag")) < 0


def test_masochist_prioritizes_damage_and_one_repeatable_trigger():
    c = "character_masochist"
    axe = "weapon_ghost_axe_1"
    assert preferred(c, ["weapon_double_barrel_shotgun_1", "weapon_scissors_1", axe]) == axe
    b = RosterBuild.from_state(c, 4, Counter(percent_damage=-100, hp_regeneration=20),
                               Counter(), 23, dict(weapons=[dict(id=axe)] * 5))
    damage = dict(id="upgrade_percent_damage", effects=[dict(key="stat_percent_damage", value=5)])
    other = dict(id="upgrade_melee_damage", effects=[dict(key="stat_melee_damage", value=2)])
    assert b.score(damage) > b.score(other)
    assert b.buy_priority(dict(id="item_turret", price=19), 36) > 0
    assert b.score(dict(id="upgrade_harvesting", effects=[dict(key="stat_harvesting", value=5)])) > 15
    donation = dict(id="item_blood_donation", effects=[dict(key="lose_hp_per_second", value=1)])
    hand = dict(donation, id="item_bloody_hand")
    assert b.score(hand) == b.score(donation) > 50
    b.items["item_bloody_hand"] = 1
    assert b.score(hand) < 0 and b.score(donation) < 0
    b.items.clear()
    b.stats["hp_regeneration"] = 10
    assert b.score(hand) < 0 and b.score(donation) < 0
    b.stats["percent_damage"] = 10
    assert b.score(other) > b.score(damage)


def test_golem_skips_healing_but_keeps_health_armor_and_shield_scaling():
    def golem(weapons):
        return RosterBuild.from_state("character_golem", 10, Counter(armor=15), Counter(), 82,
                                      dict(weapons=[dict(id="weapon_"+w) for w in weapons]))
    def upgrade(key, amount):
        return dict(id="upgrade_" + key, effects=[dict(key="stat_" + key, value=amount)])
    shields = golem(["spiky_shield_2"] * 6)
    mixed = golem(["spiky_shield_2", "rock_2"] * 3)
    rocks = golem(["rock_2"] * 6)
    for key in ("lifesteal", "hp_regeneration"):
        assert shields.score(upgrade(key, 4)) == shields.score(upgrade(key, -4)) == 0
    assert shields.score(dict(id="item_cute_monkey")) == 0
    armor = upgrade("armor", 2)
    melee = upgrade("melee_damage", 4)
    assert shields.score(armor) > mixed.score(armor) > rocks.score(armor) > 0
    assert rocks.score(melee) > mixed.score(melee) > shields.score(melee) == 0
    hp = upgrade("max_hp", 8)
    mixed_offer = dict(hp, effects=hp["effects"] + upgrade("hp_regeneration", -3)["effects"])
    assert shields.score(mixed_offer) == shields.score(hp) > 0
    assert len(mixed_offer["effects"]) == 2


def test_ghost_values_dodge_above_sixty():
    ghost = RosterBuild.from_state("character_ghost", 12, Counter(dodge=72), Counter(), 58, {})
    offer = dict(id="upgrade_dodge_2", effects=[dict(key="stat_dodge", value=6)])
    assert ghost.score(offer) >= 12
    ghost.stats["dodge"] = 90
    assert ghost.score(offer) == 0


def test_low_hp_melee_takes_a_health_buffer():
    build = RosterBuild.from_state("character_brawler", 6, Counter(attack_speed=15), Counter(), 23,
                                   dict(weapons=[dict(id="weapon_fist_2")]*6))
    health = dict(id="upgrade_max_hp_2", effects=[dict(key="stat_max_hp", value=6)])
    speed = dict(id="upgrade_attack_speed_2", effects=[dict(key="stat_attack_speed", value=10)])
    assert build.score(health) > build.score(speed)
    build.hp = 60
    assert build.score(health) < build.score(speed)


def test_result_navigation_ignores_other_controls():
    c = dict(path="/root/EndRun/Panel/MainMenuButton", enabled=True, button=True)
    state = dict(phase="game_over", scene="EndRun", ui=dict(opening=[c]))
    assert return_action(state) == c["path"]
    assert not return_action(dict(state, phase="shop"))
    assert not return_action(dict(state, scene="Shop"))
    for name in ("RetryButton", "RestartButton", "Retry/MainMenuButton", "QuitButton", "../MenuButton"):
        assert not return_action(dict(state, ui=dict(opening=[dict(c, path="/root/EndRun/"+name)])))
    assert not return_action(dict(state, ui=dict(opening=[dict(c, enabled=False)])))


def test_exit_is_only_used_for_native_return_to_menu():
    path = "/root/EndRun/MarginContainer/VBoxContainer/HBoxContainer3/ExitButton"
    cell = dict(path=path, enabled=True, button=True, text="MENU_RETURN_MAIN")
    state = dict(phase="victory", scene="EndRun", ui=dict(opening=[cell]))
    assert return_action(state) == path
    cell["text"] = "MENU_QUIT"
    assert return_action(state) is None


def test_only_acknowledge_single_ok_after_defeat():
    from v4.d5_series import LOSS_CONFIRM
    ok = dict(path=LOSS_CONFIRM, enabled=True, button=True, text="OK_BUTTON")
    retry = dict(ok, path=LOSS_CONFIRM.replace("OkButton", "RetryButton"))
    state = dict(phase="game_over", scene="Main", dead=True, ui=dict(opening=[ok]))
    assert return_action(state) == LOSS_CONFIRM
    assert not return_action(dict(state, dead=False))
    assert not return_action(dict(state, phase="victory"))
    for controls in ([ok, retry], [retry], [dict(ok, text="RETRY")], [dict(ok, enabled=False)]):
        assert return_action(dict(state, ui=dict(opening=controls))) is None


def test_confirmed_checks_recorded_source_before_export(tmp_path, monkeypatch):
    import hashlib
    from v4 import d5_series
    expected = hashlib.sha256(b"original").hexdigest()
    settings = dict(restart=False, code={"v4/runner.py": expected})
    (tmp_path/"settings.json").write_text(json.dumps(settings))
    (tmp_path/"source").mkdir()
    snapshot = tmp_path/"source"/"runner.py"
    snapshot.write_bytes(b"changed")
    result = dict(danger=5, retries=0, bridge_retry_disabled=True)
    monkeypatch.setattr(d5_series, "verify", lambda path: result)
    with pytest.raises(ValueError, match="source snapshot"):
        d5_series.confirmed(tmp_path)
    assert not (tmp_path/"verified.json").exists()
    snapshot.write_bytes(b"original")
    (tmp_path/"verified.json").write_text(json.dumps(result))
    assert d5_series.confirmed(tmp_path) == result


def test_borderless_requires_display_match():
    display = dict(borderless=True, fullscreen=False, window=[1920,1080], screen=[1920,1080],
                   position=[-1920,0], origin=[-1920,0])
    assert check_display(dict(display=display))
    for key, value in (("fullscreen", True), ("position", [0,0]), ("window", [1280,720])):
        assert not check_display(dict(display=dict(display, **{key:value})))
    for size in ([], [0,0], [1280], None):
        assert not check_display(dict(display=dict(display, window=size, screen=size)))


def test_locked_report_does_not_stop_series(tmp_path, monkeypatch, capsys):
    from v4 import d5_scoreboard, d5_series
    def locked(*args, **kwargs):
        raise PermissionError("CSV open")
    monkeypatch.setattr(d5_scoreboard, "publish", locked)
    d5_series.refresh_report(tmp_path, tmp_path/"report")
    assert "CSV open" in capsys.readouterr().out


def test_mismatched_display_blocks_start(tmp_path):
    from types import SimpleNamespace
    menu = D5Menu(tmp_path/"run", tmp_path, character=RANGER, auto_start=True, require_borderless=True)
    with pytest.raises(RuntimeError, match="Borderless screen check"):
        menu.advance(SimpleNamespace(last_hello={}), dict(phase="menu"), 0, 1, allow_restart=True)
    assert menu.starts == []


def test_live_handoff_waits_for_verification_without_connecting(tmp_path, monkeypatch):
    from v4 import d5_series
    src = tmp_path/"crazy"
    src.mkdir()
    display = dict(borderless=True, fullscreen=False, window=[1920,1080], screen=[1920,1080],
                   position=[0,0], origin=[0,0])
    d5_series.write(src/"settings.json", dict(require_borderless=True, seed=37))
    d5_series.write(src/"opening.json", dict(bridge=dict(display=display)))
    d5_series.write(src/"status.json", {})
    def complete(seconds):
        assert not (src/"verified.json").exists()
        d5_series.write(src/"verified.json", {})
    monkeypatch.setattr(d5_series.time, "sleep", complete)
    monkeypatch.setattr(d5_series, "BridgeClient", lambda: pytest.fail("Unexpected live connection"))
    d5_series.wait_for_launcher(src, ["mage"], None)
    assert d5_series.load(tmp_path/"series.json")["remaining"] == ["mage"]


def test_report_counts_only_completed_characters():
    html = render({}, (RANGER, dict(result="Playing", wave=9, hp=10, max_hp=14)), "now")
    assert "0/47" in html and "Ranger · Wave 9" in html and html.count("data-state=") == 47
    assert "Paused · 47 remaining · Ranger next" in render({}, None, "now", paused=True)
    live = RANGER, dict(result="Playing", wave=12, hp=30, max_hp=35)
    assert "Ranger · Wave 12 · Pausing after this game" in render({}, live, "now", paused=True)


def test_pacifist_saves_slots_for_support_and_prioritizes_survival():
    def build(wave, count):
        return RosterBuild.from_state("character_pacifist", wave, Counter(speed=24, dodge=24),
                                      Counter(), 42, dict(weapons=[dict(id="weapon_hand_1")]*count))
    early = build(4, 3)
    assert early.score(dict(id="weapon_hand_1")) > 0
    assert early.score(dict(id="weapon_fist_2")) < 0
    assert early.score(dict(id="weapon_taser_1")) < 0
    assert build(6, 4).score(dict(id="weapon_taser_1")) > 0
    late = build(17, 6)
    assert late.score(dict(id="weapon_taser_1")) < 0
    assert late.score(dict(id="item_silver_bullet")) <= 0
    assert late.score(dict(id="item_snail")) > 30
    assert late.score(dict(id="item_adrenaline")) > 25
    assert late.score(dict(id="upgrade_dodge", effects=[dict(key="stat_dodge", value=6)])) > 16


def test_status_lock_does_not_abort_combat(tmp_path, monkeypatch):
    from v4.danger5 import save
    original = Path.replace
    blocked = {tmp_path/"status.json": 1, tmp_path/"finish.json": 2}
    def locked(self, dest):
        if blocked[dest]:
            blocked[dest] -= 1
            raise PermissionError("reader active")
        return original(self, dest)
    monkeypatch.setattr(Path, "replace", locked)
    save(tmp_path/"status.json", {"wave": 4})
    save(tmp_path/"status.json", {"wave": 5})
    assert json.loads((tmp_path/"status.json").read_bytes())["wave"] == 5
    save(tmp_path/"finish.json", {"wave": 17})
    assert json.loads((tmp_path/"finish.json").read_bytes())["wave"] == 17


def test_live_soldier_budget_still_rejects_dangerous_stops():
    state = dict(player=dict(position=dict(x=0, y=0)), combat=dict(character_id="character_soldier"),
                 enemies=[dict(position=dict(x=200, y=30))])
    risks = [HazardRisk()] * 9
    assert safe_stop(state, risks, np.ones((9, 9)))
    assert not safe_stop(state, risks, np.full((9, 9), 1.03))
    state["attack_indicators"] = [dict(active=True)]
    assert not safe_stop(state, risks, None)
