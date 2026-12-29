import json
from collections import Counter

import pytest

from brotato_ai.ui.smg_survival import Build
from brotato_ai.ui.demon_axe import DemonBuild
from brotato_ai.ui.roster import RosterBuild, inventory_ok
from tools.launch.game_agent import summarize
from v4.d5_loadout import spare_action
from v4.d5_menu import D5Menu, effect_id
from v4.fresh_goals import OBJECTIVES, preferred_opening, rank
from v4.fresh_progress import check_interruption, five_star, history, match_records, progress


@pytest.mark.parametrize("level", range(7))
@pytest.mark.parametrize("character", ["character_mutant", "character_well_rounded", "character_ranger"])
def test_native_difficulty_choices(tmp_path, character, level):
    menu = D5Menu(tmp_path/"run", tmp_path, character=character, auto_start=True,
                  new_profile=True, difficulty=level)
    menu.starts = [dict(selection=s) for s in ("start", character, "weapon_smg_1")]
    if character == "character_ranger":
        menu.starts.append(dict(selection="weapon_smg_1"))
    buttons = [dict(path=f"/root/DifficultySelection/Inventories/Inventory1/@InventoryElement@{i}",
                    item=f"difficulty_{i}", button=True, enabled=True) for i in range(7)]
    state = dict(scene="DifficultySelection", ui=dict(opening=buttons), build=dict(character_id=character))
    assert menu.next_setup_choice(state)["selection"] == f"difficulty_{level}"
    buttons[level]["enabled"] = False
    assert menu.next_setup_choice(state) is None


def test_native_credit_requires_all_checks(tmp_path):
    path = tmp_path / "match-001/profile/Brotato/765123/save_v3_2.json"
    path.parent.mkdir(parents=True)
    char = "character_mutant"
    best = dict(wave_number=20, difficulty_value=5, retries=0, is_coop=False, enemy_speed=1,
                enemy_health=1, enemy_damage=1)
    zone = dict(zone_id=0, max_difficulty_beaten=best, max_selectable_difficulty=6)
    raw = dict(characters_unlocked=[int(effect_id(char))], data=dict(is_unlock_all_save=0),
               difficulties_unlocked=[dict(character_id=c, zones_difficulty_info=[zone])
                                      for c in (char, "character_mage")])
    path.write_text(json.dumps(raw))
    assert progress(tmp_path) == ({char: 6}, {char: 5})
    assert five_star(tmp_path) == {char}
    for k, value in dict(wave_number=19, retries=1, is_coop=True, enemy_speed=.9,
                         enemy_damage=.7, enemy_health=.8, difficulty_value=4).items():
        zone["max_difficulty_beaten"] = dict(best, **{k: value})
        path.write_text(json.dumps(raw))
        assert not five_star(tmp_path)
    raw["data"]["is_unlock_all_save"] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="fresh"):
        progress(tmp_path)


def test_shop_recovery_links_only_the_exact_played_waves(tmp_path):
    prior = tmp_path / "prior"
    match = prior / "match-001"
    folder = match / "profile/Brotato/player"
    folder.mkdir(parents=True)
    char = "character_multitasker"
    cfg = dict(character=char, danger=5, new_match=True, objective="recycle", background_updates=True)
    meta = dict(steps=527, updates=2, inference_only=12)
    opening = dict(choices=[dict(selection="start"), dict(selection=char)])
    player = dict(effects={}, current_character=char, current_level=4, gold=71, max_health_end_of_wave=22,
                  weapons=[dict(my_id="weapon_stick_1")]*4, items=[])
    saved = dict(players_data=[player], has_run_state=True, current_wave=3, current_difficulty=5,
                 current_zone=0, is_endless_run=False, retries=0, is_coop_run=False,
                 enemy_scaling=dict(health=1, speed=1, damage=1), paid_reroll_count=[0], free_rerolls=[0])
    unlocked = dict(characters_unlocked=[int(effect_id(char))], data=dict(is_unlock_all_save=0),
                    difficulties_unlocked=[dict(character_id=char, zones_difficulty_info=[
                        dict(zone_id=0, max_difficulty_beaten=dict(wave_number=0), max_selectable_difficulty=5)])])
    (folder / "save_v3_2.json").write_text(json.dumps(unlocked))
    (folder / "run_v3_2.json").write_text(json.dumps(dict(current_run_state=saved)))
    (prior / "session.json").write_text(json.dumps(dict(meta, state="error")))
    (match / "opening.json").write_text(json.dumps(opening))
    (match / "status.json").write_text(json.dumps(dict(wave=3, time_scale=1, match_steps=528)))
    (match / "waves.jsonl").write_text("".join(
        json.dumps(dict(wave=n, outcome="training"))+"\n" for n in (1, 2, 3)))
    decisions = match / "decisions.jsonl"
    decisions.write_text("".join(json.dumps(dict(wave_number=n))+"\n" for n in (1, 2, 3) for _ in range(180)))
    resume = dict(cfg, new_match=False, continued_from=prior.name)
    chain = [(tmp_path / "resume", resume, None), (prior, cfg, meta)]
    section, records, ledger = match_records(chain, opening)
    assert section == 1 and [r["wave"] for r in records] == [1, 2, 3]
    assert ledger == [dict(session=prior.name, shop=3, pending_action=1)]
    with pytest.raises(ValueError, match="Resume does not match"):
        match_records(chain, dict(choices=[]))
    with pytest.raises(ValueError, match="decision record"):
        check_interruption(prior, cfg, dict(meta, inference_only=10))
    (folder / "run_v3_2.json").write_text(json.dumps(dict(current_run_state=dict(saved, retries=1))))
    with pytest.raises(RuntimeError, match="no retries"):
        check_interruption(prior, cfg, meta)


def test_stop_right_after_shop_accepts_only_an_unplayed_wave(tmp_path):
    match = tmp_path / "match-001"
    profile = match / "profile/Brotato/player"
    profile.mkdir(parents=True)
    char = "character_apprentice"
    cfg = dict(character=char, danger=5, objective="reckless", background_updates=True)
    meta = dict(steps=499, updates=1, inference_only=1)
    player = dict(effects={}, current_character=char, current_level=7, gold=27, max_health_end_of_wave=3,
                  weapons=[dict(my_id="weapon_smg_1")]*6, items=[dict(my_id=char)])
    saved = dict(players_data=[player], has_run_state=True, current_wave=5, current_difficulty=5,
                 current_zone=0, is_endless_run=False, retries=0, is_coop_run=False,
                 enemy_scaling=dict(health=1, speed=1, damage=1), paid_reroll_count=[0], free_rerolls=[0])
    zone = dict(zone_id=0, max_difficulty_beaten=dict(wave_number=0), max_selectable_difficulty=5)
    unlocked = dict(characters_unlocked=[int(effect_id(char))], data=dict(is_unlock_all_save=0),
                    difficulties_unlocked=[dict(character_id=char, zones_difficulty_info=[zone])])
    (profile / "save_v3_2.json").write_text(json.dumps(unlocked))
    (profile / "run_v3_2.json").write_text(json.dumps(dict(current_run_state=saved)))
    (tmp_path / "session.json").write_text(json.dumps(dict(meta, state="stop")))
    status = dict(wave=6, wave_length=45, wave_left=44.87, kills=0, materials=27, physics_hz=60,
                  hp=3, max_hp=3, time_scale=1, match_steps=500, outcome="stop")
    row = dict(selected_role="next_wave", wave=dict(number=5), counters=dict(materials=27),
               build=dict(character_id=char, weapons=[dict(id="weapon_smg_1")]*6,
                          items=[dict(id=char)], stats=dict(stat_max_hp=3)))
    (match / "shop.jsonl").write_text(json.dumps(row))
    records = [json.dumps(dict(wave_number=n)) for n in range(1, 6) for _ in range(100)]
    (match / "decisions.jsonl").write_text("\n".join(records))
    def check(**kwargs):
        (match / "status.json").write_text(json.dumps(dict(status, **kwargs)))
        return check_interruption(tmp_path, cfg, meta)

    assert check() == (char, 5, "reckless", 5, 0)
    for k, v in dict(wave=7, wave_left=40, kills=1, hp=2, time_scale=2, materials=28, match_steps=499).items():
        with pytest.raises(ValueError):
            check(**{k: v})
    row["build"]["items"].append({"id": "item_bat"})
    (match / "shop.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError):
        check()
    row["build"]["items"].pop()
    (match / "shop.jsonl").write_text(json.dumps(row))
    records[-1] = json.dumps(dict(wave_number=6))
    (match / "decisions.jsonl").write_text("\n".join(records))
    with pytest.raises(ValueError, match="decision record"):
        check()


def test_disconnected_model_rejected(tmp_path):
    for i in range(2):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(dict(
            initial="a", games=1, rollout=256, new_profile=i==0, continued_from="0" if i else None)))
        (folder / "integrity.json").write_text(json.dumps(dict(
            initial="a", final="b", steps=299, updates=1, trained_steps=256, reload=True)))
    with pytest.raises(ValueError, match="chain"):
        list(history(tmp_path / "1"))


def test_optional_unlock_goals():
    build = Build(5, (1,)*6, Counter(), Counter(), 22)
    xp = dict(id="item_scar", effects=[dict(key="xp_gain", value=20)], price=60)
    lens = dict(id="upgrade_range_1", effects=[dict(key="stat_range", value=30)])
    assert rank(None, build, xp, 60) == build.buy_priority(xp, 60)
    assert rank("growth", build, xp, 60) > rank(None, build, xp, 60)
    assert rank("range", build, lens) > rank(None, build, lens)
    build.stats["range"] = 300
    assert rank("range", build, lens) == rank(None, build, lens)
    for goal in OBJECTIVES:
        assert rank(goal, build, dict(id="item_bait", price=3), 60) == 0


def test_opening_goal_announced(tmp_path):
    match = tmp_path / "match-001"
    match.mkdir()
    (tmp_path / "config.json").write_text(json.dumps(dict(objective_text=OBJECTIVES["growth"])))
    (match / "opening.json").write_text(json.dumps(dict(choices=[dict(selection="difficulty_2")])))
    assert summarize(match, 1) == "第1波，危险2。争取第6波前升到10级。"


def test_bull_values_area_and_safe_self_damage():
    build = RosterBuild.from_state("character_bull", 5, Counter(armor=10, hp_regeneration=20),
                                   Counter(), 38, {})
    def buying(item):
        return build.buy_priority(dict(id="item_"+item, price=47), 80)
    assert buying("blood_donation") > buying("plastic_explosive") > buying("dynamite") > 0
    assert buying("tardigrade") == 0
    build.items["item_blood_donation"] = 1
    assert buying("blood_donation") == 0


def test_bull_needs_space_to_recover_and_mage_needs_to_survive_a_hit():
    def upgrade(key, amount):
        return dict(id="upgrade_"+key, effects=[dict(key="stat_"+key, value=amount)])
    bull = RosterBuild.from_state("character_bull", 10, Counter(hp_regeneration=75, speed=21),
                                  Counter(), 69, {})
    assert bull.score(upgrade("speed", 9)) > bull.score(upgrade("hp_regeneration", 4))
    bull.stats["speed"] = 42
    assert bull.score(upgrade("speed", 9)) < bull.score(upgrade("hp_regeneration", 4))
    mage = RosterBuild.from_state("character_mage", 9, Counter(attack_speed=35, armor=3),
                                  Counter(), 21, dict(weapons=[dict(id="weapon_taser_1")]*6))
    assert mage.score(upgrade("max_hp", 6)) > mage.score(upgrade("attack_speed", 15))
    mage.hp = 48
    assert mage.score(upgrade("max_hp", 6)) < mage.score(upgrade("attack_speed", 15))


def test_weaponless_beast_master_buys_pets():
    c = "character_beast_master"
    assert inventory_ok(c, []) and not inventory_ok(c, ["weapon_stick_1"])
    build = RosterBuild.from_state(c, 2, Counter(), Counter(), 15, {})
    assert build.buy_priority(dict(id="item_catling_gun", tags=["pet"], price=60), 75) > 0
    assert build.buy_priority(dict(id="weapon_smg_1", price=12), 75) == 0


def test_wounded_uses_shields_and_evasion_instead_of_healing():
    build = RosterBuild.from_state("character_wounded", 8, Counter(speed=5), Counter(), 1,
                                   dict(weapons=[dict(id="weapon_smg_1")] * 6))
    shield = dict(id="item_tardigrade", price=80)
    def upgrade(key, gain):
        return dict(id="upgrade_" + key, effects=[dict(key="stat_" + key, value=gain)])
    for key in ("max_hp", "armor", "hp_regeneration", "lifesteal"):
        assert not build.score(upgrade(key, 5))
    assert build.score(shield) > build.score(upgrade("dodge", 6)) > 0
    assert build.score(upgrade("speed", 3)) > 0
    build.stats["dodge"] = 60
    assert not build.score(upgrade("dodge", 6))
    assert build.score(dict(id="item_blood_donation")) < 0
    trade = dict(id="item_test", effects=[dict(key="stat_max_hp", value=-3),
                                         dict(key="stat_ranged_damage", value=2)])
    assert build.score(trade) > 0 and len(trade["effects"]) == 2


def test_wounded_can_trade_armor_and_hp_capacity_for_damage():
    def build(character):
        return RosterBuild.from_state(character, 9, Counter(speed=5, dodge=30),
                                      Counter(), 1, dict(weapons=[dict(id="weapon_smg_1")] * 6))
    wounded, mutant = build("character_wounded"), build("character_mutant")
    cap = dict(id="item_handcuffs", price=85, effects=[
        dict(key="stat_ranged_damage", value=8), dict(key="hp_cap", value=0)])
    cannon = dict(id="item_glass_cannon", price=85, effects=[
        dict(key="stat_percent_damage", value=25), dict(key="stat_armor", value=-3)])
    for offer in [cap, cannon]:
        assert wounded.buy_priority(offer, 120) > 0
        assert mutant.buy_priority(offer, 120) == 0
    assert cannon["effects"][1]["value"] == -3
    assert wounded.score(dict(id="item_adrenaline")) == 0
    assert wounded.score(dict(id="item_heal", effects=[
        dict(key="lose_hp_per_second", value=1), dict(key="stat_ranged_damage", value=8)])) < 0


def test_workshop_opening_and_shop(tmp_path):
    c = "character_old"
    menu = D5Menu(tmp_path/"run", tmp_path, character=c, auto_start=True,
                  new_profile=True, objective="workshop")
    menu.starts = [dict(selection="start"), dict(selection=c)]
    items = ["weapon_double_barrel_shotgun_1", "weapon_wrench_1"]
    buttons = [dict(path=f"/root/WeaponSelection/Inventories/Inventory1/@InventoryElement@{i}",
                    item=w, enabled=True, button=True) for i, w in enumerate(items)]
    state = dict(scene="WeaponSelection", ui=dict(opening=buttons), build=dict(character_id=c))
    assert menu.next_setup_choice(state)["selection"] == items[1]
    build = RosterBuild.from_state(c, 2, Counter(speed=-10), Counter(), 17,
                                   dict(weapons=[dict(id=items[1])]))
    assert rank("workshop", build, dict(id=items[1], price=16), 70) > 0
    assert rank("workshop", build, dict(id=items[0], price=16), 70) == 0
    assert rank("workshop", build, dict(id="item_statue", price=50), 70) > 0


def test_old_stops_seeking_negative_speed_after_streamer_unlock(tmp_path, monkeypatch):
    c = "character_old"
    menu = D5Menu(tmp_path/"run", tmp_path, character=c, auto_start=True,
                  new_profile=True, objective="workshop")
    build = RosterBuild.from_state(c, 7, Counter(speed=-17), Counter(), 32,
                                   dict(weapons=[dict(id="weapon_wrench_1")]))
    snail = dict(id="item_snail", price=48, effects=[dict(key="stat_speed", value=-3)])
    faster = dict(id="upgrade_speed_2", effects=[dict(key="stat_speed", value=6)])
    assert menu.rate_trade(build, snail, 100) > 0
    assert menu.rate_trade(build, faster) == 0
    snap = dict(hordes=[], challenges=[int(effect_id("chal_slow"))], stats={}, level=10)
    monkeypatch.setattr("v4.d5_menu.snapshot", lambda *a: snap)
    monkeypatch.setattr("v4.d5_menu.validate", lambda *a, **kw: None)
    menu.sync(7, 100)
    assert menu.rate_trade(build, snail, 100) == 0
    assert menu.rate_trade(build, faster) > 0
    assert menu.rate_trade(build, dict(id="weapon_double_barrel_shotgun_1", price=21), 100) == 0
    assert menu.rate_trade(build, dict(id="weapon_wrench_1", price=21), 100) > 0


def test_bot_o_mine_needs_engineering_damage_on_the_weapon_itself():
    from brotato_ai.control.trajectory import melee_loadout
    c = "character_engineer"
    screw, plank, wrench = "weapon_screwdriver_1", "weapon_plank_1", "weapon_wrench_1"
    assert preferred_opening("tools", [wrench, plank, screw]) == screw
    assert preferred_opening("tools", [wrench, plank]) == plank
    weapons = [dict(id=screw)]*3
    build = RosterBuild.from_state(c, 5, Counter(engineering=18), Counter(), 23,
                                   dict(weapons=weapons))
    assert rank("tools", build, dict(id=screw, price=24), 90) > 0
    assert rank("tools", build, dict(id=plank, price=24), 90) > 0
    assert rank("tools", build, dict(id=wrench, price=24), 90) == 0
    combat = dict(character_id=c, melee_count=3, weapons=weapons)
    assert melee_loadout(dict(combat=combat))
    assert not melee_loadout(dict(combat=dict(combat, weapons=[dict(id=wrench)]*3)))


def test_different_weapons_reserve_slots_and_reward_new_sets():
    def score(character, names, offered, tier=1):
        weapons = [dict(id=f"weapon_{name}_1") for name in names.split()]
        build = RosterBuild.from_state("character_"+character, 4, Counter(), Counter(), 28,
                                       dict(weapons=weapons))
        return build.buy_priority(dict(id=f"weapon_{offered}_{tier}", price=25), 80)
    assert score("gladiator", "spear", "spear", 2) == 0
    assert score("gladiator", "spear", "scissors") > score("gladiator", "spear", "hand")
    assert score("vagabond", "spear", "hand") > score("vagabond", "spear", "fist")
    assert score("vagabond", "spear scissors hand", "fist") == 0
    assert score("vagabond", "spear scissors hand", "sword", 2) > 0
    assert score("vagabond", "spear scissors hand sword rock hammer", "spear") > 0


def test_harvesting_can_seed_income_before_the_elites():
    build = RosterBuild.from_state("character_engineer", 8, Counter(armor=2, speed=16),
                                   Counter(item_cute_monkey=4), 25,
                                   dict(weapons=[dict(id="weapon_screwdriver_1")]*6))
    regen = dict(id="upgrade_hp_regeneration_3", effects=[dict(key="stat_hp_regeneration", value=4)])
    harvest = dict(id="upgrade_harvesting_3", effects=[dict(key="stat_harvesting", value=10)])
    assert build.score(harvest) > build.score(regen)
    build.stats["harvesting"] = 60
    assert build.score(harvest) < build.score(regen)
    build.stats["harvesting"] = 0
    build.wave = 17
    assert build.score(harvest) < build.score(regen)


def test_mine_build_values_blast_damage_and_radius():
    def build(weapon):
        return RosterBuild.from_state("character_engineer", 12, Counter(engineering=60),
                                      Counter(), 58, dict(weapons=[dict(id=weapon)]*6))
    mines = build("weapon_screwdriver_1")
    turrets = build("weapon_wrench_1")
    for name in ("item_plastic_explosive", "item_dynamite", "item_explosive_shells"):
        effects = [dict(key="stat_percent_damage", value=-15)] if name == "item_explosive_shells" else []
        offer = dict(id=name, price=85, effects=effects)
        assert mines.buy_priority(offer, 100) > 0
        assert not turrets.buy_priority(offer, 100)


def test_harvesting_compounds_only_through_final_shop_and_tree_goal_preserves_trees():
    from brotato_ai.ui.smg_survival import crown_gain
    assert crown_gain(9, 25) == 152
    assert crown_gain(9, -5) == crown_gain(18, 100) == 0
    build = Build(9, (1,)*6, Counter(harvesting=25), Counter(), 45)
    assert build.buy_priority(dict(id="item_crown", price=127), 315) > 0
    worm = dict(id="item_lootworm", price=55)
    assert rank(None, build, worm, 124) > 0
    assert rank("trees", build, worm, 124) == 0
    assert rank("trees", build, worm) < 0


def test_farmer_goal_counts_growth_and_uses_a_late_opportunity():
    from brotato_ai.ui.entrepreneur import ShotgunBuild
    build = ShotgunBuild(18, (2,)*6, Counter(harvesting=185), Counter(), 65)
    upgrade = dict(id="upgrade_harvesting", effects=[dict(key="stat_harvesting", value=5)])
    damage = dict(id="upgrade_damage", effects=[dict(key="stat_ranged_damage", value=2)])
    assert rank("harvest", build, upgrade) > rank("harvest", build, damage)
    # 190 + ceil(190 * .05) is exactly 200, just before wave 20.
    build.stats["harvesting"] = 190
    assert rank("harvest", build, upgrade) == rank(None, build, upgrade)
    loss = dict(id="item_trade", effects=[dict(key="stat_harvesting", value=-2)])
    assert rank("harvest", build, loss) < rank(None, build, loss)
    build.stats["harvesting"] = 185
    crown = dict(id="item_crown", price=120)
    assert rank("harvest", build, crown, 130) > rank(None, build, crown, 130)
    build.items["item_crown"] = 1
    assert rank("harvest", build, upgrade) == rank(None, build, upgrade)
    build.wave = 19
    assert rank("harvest", build, upgrade) == rank(None, build, upgrade)
    build.stats["harvesting"] = 196
    assert rank("harvest", build, upgrade) > rank("harvest", build, damage)
    build.stats["harvesting"] = 200
    assert rank("harvest", build, loss) == rank(None, build, loss)


def test_bait_goal_respects_readiness():
    bait = dict(id="item_bait", price=5)
    build = Build(9, (1,)*6, Counter(), Counter(), 45)
    assert rank("bait", build, bait, 100) > 0
    build.hp = 14
    assert rank("bait", build, bait, 100) == 0
    build.hp = 45
    build.items["item_bait"] = 2
    assert rank("bait", build, bait, 100) == 0


def test_bait_with_a_single_weapon_slot():
    def build(tier=2, wave=10):
        return RosterBuild.from_state("character_one_arm", wave, Counter(), Counter(), 48,
                                      dict(weapons=[dict(id=f"weapon_double_barrel_shotgun_{tier}")]))
    bait = dict(id="item_bait", price=41)
    assert rank("bait", build(1), bait, 85) == 0
    assert rank("bait", build(), bait, 85) > 0
    assert rank(None, build(), bait, 85) == 0
    last = build(4, 19)
    last.items["item_bait"] = 1
    assert rank("bait", last, bait, 85) == 0
    last.stats["armor"], last.hp = 11, 76
    assert rank("bait", last, bait, 85) > 0
    last.items["item_bait"] = 2
    assert rank("bait", last, bait, 85) == 0


def test_one_hp_challenge_uses_an_early_axe_or_a_useful_item_with_enough_axes():
    build = DemonBuild(1, (1, 1), Counter(), Counter(), 4)
    axe = dict(id="weapon_ghost_axe_1", price=3)
    assert not rank(None, build, axe, 10)
    assert rank("reckless", build, axe, 10) > 0
    assert not rank("reckless", build, dict(axe, price=4), 10)
    assert not rank("reckless", build, dict(axe, id="weapon_pistol_1"), 10)
    boots = dict(id="item_boots", price=3, effects=[dict(key="stat_speed", value=4)])
    assert not rank("reckless", build, boots, 10)
    build.guns = (1, 1, 1)
    assert rank("reckless", build, boots, 10) > 0
    assert not rank("reckless", build, dict(boots, price=4), 10)
    assert not rank("reckless", build, dict(boots, id="item_blood_donation"), 10)
    build.wave = 3
    assert not rank("reckless", build, axe, 10)


def test_apprentice_one_hp_goal_is_temporary_and_rebuilds_health():
    guns = [dict(id="weapon_smg_1")] * 5
    b = RosterBuild.from_state("character_apprentice", 4, Counter(), Counter(), 5, dict(weapons=guns))
    armor = dict(id="item_leather_vest", price=36, effects=[
        dict(key="stat_max_hp", value=-3), dict(key="stat_armor", value=2)])
    hp = dict(id="upgrade_max_hp_2", price=40, effects=[dict(key="stat_max_hp", value=6)])
    assert rank("reckless", b, armor, 44) > 0
    assert not rank(None, b, armor, 44)
    assert rank("reckless", b, hp) < 0
    assert rank("reckless", b, dict(id="item_tardigrade", price=26), 30) > 0
    b.hp = 1
    assert not rank("reckless", b, armor, 44)
    assert not rank("reckless", b, hp, 44)
    assert rank("reckless", b, hp) > 30
    assert rank(None, b, hp, 44) > 0
    b.wave = 8
    assert rank("reckless", b, hp, 44) > 0


def test_recycling_never_targets_the_main_loadout_or_store():
    c = "character_multitasker"
    weapons = [dict(id="weapon_stick_1")] * 3
    build = RosterBuild.from_state(c, 3, Counter(), Counter(), 17, dict(weapons=weapons))
    spare = "weapon_pistol_1"
    assert rank("recycle", build, dict(id=spare, price=20), 60) > 0
    assert rank("recycle", build, dict(id=spare, price=20), 23) == 0
    assert rank("recycle", build, dict(id="weapon_pistol_2", price=20), 60) == 0
    native = dict(path="/root/Shop/Weapons/InventoryElement", enabled=True, button=True, item=spare)
    state = dict(phase="shop", build=dict(character_id=c, weapons=weapons), ui=dict(inventory=[native]))
    assert spare_action(state, None) is None
    weapons.append(dict(id=spare))
    assert spare_action(state, None)["role"] == "open_spare"
    native["path"] = "/root/Shop/ShopItem/InventoryElement"
    assert spare_action(state, None) is None
    native["path"] = "/root/Shop/Popup/RecycleButton"
    assert spare_action(state, None) is None
    assert spare_action(state, spare)["role"] == "recycle_spare"
    native["item"] = "weapon_stick_1"
    assert spare_action(state, spare) is None
    weapons.append(dict(id=spare))
    assert spare_action(state, None) is None
