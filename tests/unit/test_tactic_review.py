import json

import pytest

from tools.launch.tactic_review import measure


def log(section, name, *rows):
    section.mkdir(exist_ok=True)
    (section / (name + ".jsonl")).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def test_review_excludes_cleanup_shop_spending_and_interrupted_duplicates(tmp_path):
    early, late = tmp_path / "first", tmp_path / "second"
    wave = dict(wave=1, outcome="training", hp_drops=0, materials=34, hp=22, max_hp=22)
    log(early, "waves", wave, dict(wave, wave=2, outcome="stop"))
    log(early, "closing", dict(wave=1, seconds_left=4.7, materials=88, combat_kills=10),
        dict(wave=1, seconds_left=.16, materials=99, combat_kills=15, roster_count=8,
             peak_roster=21, pending_removal=0, peak_before_death_signal=19, observed_arrivals=23),
        dict(wave=1, seconds_left=0., materials=140, combat_kills=88, roster_count=0, peak_roster=90))
    log(early, "shop", dict(wave={"number":1}, counters=dict(materials=140, kills=88),
                            selected_role="upgrade_choice"))
    log(early, "encounters", dict(wave=1, elite_waves=[2], hordes=[], elites_killed=0,
                                  character_counter=500))
    log(late, "waves", dict(wave, wave=2, materials=11), dict(wave, wave=2, outcome="victory"))
    log(late, "shop", dict(wave={"number":1}, counters=dict(materials=11), selected_role="next_wave"))
    log(late, "encounters", dict(wave=2, elite_waves=[2], hordes=[], elites_killed=1,
                                weapon_damage=["90", "33"], bag_after_wave=37, total_bonus_gold=295,
                                character_counter=694, item_counters={"item_lootworm": 8}))
    log(late, "decisions", dict(wave_number=2, battle_tactic="medical"), dict(wave_number=2, battle_tactic=""))
    log(late, "damage", dict(wave=2, lost=9))
    a, b = measure([early, late], dict(character="character_doctor", result="victory", wave=2, session="a"))
    assert a["combat_kills"] == 15
    assert (a["roster_count"], a["peak_roster"], a["pending_removal"]) == (8, 21, 0)
    assert (a["peak_before_death_signal"], a["observed_arrivals"]) == (19, 23)
    assert b["observed_arrivals"] is None and b["pending_removal"] is None
    assert (a["pre_timer_gain"], a["gain_through_first_menu"], a["leaving_shop"]) == (65, 106, 11)
    assert a["defeated_elite"] is None and b["defeated_elite"] == 1
    assert b["weapon_damage"] == 123 and b["observed_loss"] == 9
    assert a["bag_after_wave"] is None and a["total_bonus_gold"] is None
    assert (b["bag_after_wave"], b["total_bonus_gold"]) == (37, 295)
    assert a["character_delta"] is None
    assert (b["character_counter"], b["character_delta"]) == (694, 194)
    assert a["lootworm_counter"] is None and b["lootworm_counter"] == 8
    assert a["decisions"] is None and a["tactic_inputs"] is None
    assert (b["decisions"], b["tactic_inputs"], b["tactics"]) == (2, 1, "medical=1")
    assert b["combat_kills"] is None and b["gain_through_first_menu"] is None


def test_death_keeps_missing_observations_distinct_from_zeros(tmp_path):
    log(tmp_path, "waves", dict(wave=1, outcome="training", hp=15, materials=30))
    log(tmp_path, "closing", dict(wave=1, seconds_left=.18, materials=106, combat_kills=99))
    info = dict(character="character_lich", result="death", wave=1, session="b")
    row, = measure([tmp_path], info)
    assert row["died"] and row["combat_kills"] is None and row["pre_timer_gain"] is None
    assert row["hp_drops"] is None and row["defeated_elite"] is None
    with pytest.raises(ValueError, match="Missing waves"):
        list(measure([tmp_path], dict(info, wave=2)))


def test_attack_passes_use_observed_crossings_instead_of_input_counts(tmp_path):
    from tools.launch.guide_review import attack_observations
    log(tmp_path, "combat", dict(wave=12, max_hp=35, stats=dict(armor=-1, dodge=0,
        percent_damage=78, attack_speed=90, crit_chance=44)))
    log(tmp_path, "encounters", dict(wave=9, weapon_damage=["890","1100"]),
        dict(wave=10, weapon_damage=["1000","unknown"]))
    log(tmp_path, "near-misses", dict(kind="charge"), dict(kind="charge"), dict(kind="projectile"))
    log(tmp_path, "decisions", *[dict(battle_tactic="shot_step")]*20)
    assert attack_observations([tmp_path], dict(wave=12)) == [
        "78% / 90% / 44%", "35 / -1 / 0%", "1,990 on wave 9", "1", "2"]


def test_attack_streak_requires_completed_waves_and_observed_hp():
    from tools.launch.guide_review import attack_results
    rows = [dict(wave=w, hp_drops=0, died=False, pre_timer_gain=115,
                 elite_wave=False, defeated_elite=None) for w in range(1, 14)]
    rows[10].update(elite_wave=True, defeated_elite=1)
    rows[11].update(hp_drops=2)
    rows[-1].update(died=True, elite_wave=True, hp_drops=3)
    assert attack_results(rows) == ["11", "5", "1,150", "1/1"]
    rows[0].update(pre_timer_gain=None)
    assert attack_results(rows)[2] == "—"
    rows[0].update(hp_drops=None)
    assert attack_results(rows[:5]) == ["—"]*4
    assert attack_results([dict(rows[1], wave=1, died=True)]) == ["0", "0", "—", "—"]


def test_mechanic_review_requires_contact_timing_and_actual_stats():
    from tools.launch.tactic_review import contact_group, opening_damage
    event = dict(contacts=[dict(position=dict(x=20, y=30), time=1000)],
                 frames=[dict(time=989, enemies=[dict(position=dict(x=x, y=30)) for x in (25, 170, 171)]),
                         dict(time=1001, enemies=[])])
    assert contact_group(event) == 2
    event["frames"][0]["time"] = 899
    assert contact_group(event) is None
    event["contacts"] *= 2
    assert contact_group(event) is None
    samples = [dict(left=t, stats=dict(percent_damage=g)) for t,g in ((59,-80),(50,-60),(45,-20))]
    assert opening_damage(samples) == 20
    assert opening_damage(samples[:1]) is None


def test_soldier_controls_join_the_observed_tick_and_in_range_weapon(tmp_path):
    from tools.launch.tactic_review import fire_windows, sampled_controls, tactics
    items = [dict(wave=7, tick=i, left=15, nearest=310,
                  weapons=[dict(ready=True, range=reach)] if reach else [dict(ready=False, range=400)])
             for i,reach in enumerate((300, 410, 410, 0, 0, 0))]
    log(tmp_path, "combat", *items)
    log(tmp_path, "decisions", *[dict(wave_number=7, tick=i, battle_tactic="", final_action=a)
                                for i,a in enumerate((0,0,2,3,0))])
    selected = sampled_controls([tmp_path])
    tactics([tmp_path], sampled_inputs=selected)
    items[3]["weapons"][0]["cooldown_seconds"] = .23
    items[4]["weapons"][0]["cooldown_seconds"] = .21
    assert fire_windows(items, selected) == dict(ready_stop=1, ready_target=2, cooldown_move=1, cooling_target=2,
                                                long_cooldown_move=1, long_cooldown_target=1)
    assert fire_windows(items, {})["ready_target"] is None


def test_mechanic_results_separate_phases_and_partial_deaths():
    from tools.launch.guide_review import mechanic_results
    line = dict(wave=1, died=False, observed_loss=12, pre_timer_hp_regained=8, pre_timer_gain=64,
                samples_at_full_hp=0, combat_samples=22)
    rows = list(mechanic_results("character_lich", [line, dict(line, wave=11, pre_timer_hp_regained=None),
                                                    dict(line, wave=12, died=True)]))
    assert rows == [["1", "Injured samples 22/22", "12", "8", "64"],
                    ["11", "Injured samples 22/22", "12", "—", "64"]]


def test_reach_when_ready_requires_the_ready_weapon_itself_to_be_in_range():
    from tools.launch.tactic_review import movement
    weapons = [dict(range=150, cooldown_seconds=.15), dict(range=250, cooldown_seconds=.25)]
    assert movement([dict(nearest=180, weapons=[dict(range=200)])])["ready_samples"] is None
    rows = [dict(nearest=gap, weapons=weapons) for gap in (150, 180, 260, None)]
    result = movement(rows)
    assert (result["ready_samples"], result["ready_in_reach"]) == (3, 1)
    assert (result["samples_with_target"], result["samples_in_reach"]) == (3, 2)


def test_actual_spacing_and_stop_counts_are_independent_of_labels(tmp_path):
    log(tmp_path, "waves", dict(wave=1, outcome="training", hp=15, materials=30))
    point = dict(wave=1, left=12., width=1500, height=1000, x=1460., y=210., nearest=176.,
                 nearest_tree=None, nearest_turret=211., weapons=[dict(range=175)])
    log(tmp_path, "combat", point, dict(point, nearest=170., nearest_tree=339., y=21.),
        dict(point, nearest=None, nearest_turret=None), dict(point, left=0., nearest=55.))
    entry = dict(wave_number=1, battle_tactic="", final_action=0, override=False)
    log(tmp_path, "decisions", entry, dict(entry, final_action=8, override=True))
    row, = measure([tmp_path], dict(character="character_soldier", result="death", wave=1, session="s"))
    assert row["stop_inputs"] == row["changed_inputs"] == 1
    assert row["tactic_inputs"] == 0 and row["combat_samples"] == 3
    assert row["samples_in_reach"] == 1 and row["samples_with_target"] == 2
    assert row["median_enemy_gap"] == 173 and row["median_tree_gap"] == 339
    assert row["median_wall_gap"] == 40 and row["median_turret_gap"] == 211


def test_guide_report_uses_departure_loadout_and_excludes_unguided_attempt(tmp_path, capsys):
    from brotato_ai.ui.build_guides import record
    from tools.launch.guide_review import report
    guide = record("character_brawler", 5)
    assert not record("character_brawler", 5, "bait")
    assert not record("character_brawler", 3)
    assert guide["weapons"] == ["claw"]
    info = dict(session="check", character="character_brawler", result="death", wave=2)
    (tmp_path/"opening.json").write_text(json.dumps(dict(weapon=["weapon_claw_1"]*2)), encoding="utf8")
    gear = dict(items=[dict(id="item_coffee"),dict(id="item_triangle_of_power")],
                weapons=[dict(id="weapon_claw_2")]*6)
    log(tmp_path, "shop", dict(wave={"number":1},selected_role="next_wave",build=gear))
    log(tmp_path, "decisions", dict(wave_number=2, battle_tactic="combo", final_action=4))
    log(tmp_path, "combat", dict(wave=2, left=23, nearest=151))
    report([([tmp_path], info, dict(guide=guide)), ([tmp_path], dict(info,session="old"), {})])
    result = capsys.readouterr().out
    assert "2× Claw I | 2 | 6× Claw II | Coffee | Triangle Of Power" in result
    assert "combo 1" in result and "151 px to enemy" in result
    assert "old/verified-game" not in result and "Lost on 2" in result

