"""Native roster selections, movement, reporting and safe series transitions."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from brotato_ai.control.trajectory import melee_loadout, safe_stop
from brotato_ai.domain.decisions import HazardRisk
from brotato_ai.ui.roster import PROFILES, RosterBuild, preferred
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


def test_stop_to_fire_only_in_a_safe_lane():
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
