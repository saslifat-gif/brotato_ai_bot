"""Consistency checks on small, intentionally incomplete evaluation records."""
import gzip
import json

import pytest

from v4.d5_report import trades
from v4.verify_danger5 import native_rows, verify


def block(wave, gold=30, danger=5):
    return (f"--Run Data--\nCharacter: character_well_rounded\nWave: {wave}\nDanger: {danger}\n"
            f"Gold: {gold}\nLevel ups: 0\nItems: character_well_rounded, \n"
            "Weapons: weapon_smg_1, \n--Run Data end--\n")


def sample(n):
    return dict(tick=n, published_at_ms=n*10, wave=dict(number=n, duration=90, time_left=89.9),
                requested=2, applied=3, enemies=[])


def save_samples(root, frames):
    with gzip.open(root/"samples.jsonl.gz", "wt") as stream:
        for frame in frames:
            print(json.dumps(frame), file=stream)


def test_new_game_scoped_to_latest_opening():
    entries = native_rows(block(9, 100) + "is_run_lost\n" + block(1) + block(1, 56) + block(2, 4))
    assert [(w, len(rows)) for w, rows in entries] == [(1, 2), (2, 1)]


def test_invalid_native_danger():
    with pytest.raises(ValueError, match="difficulty"):
        native_rows(block(1) + block(2, 8, 4))


@pytest.fixture
def one_wave(tmp_path):
    def put(name, value):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf8")
    put("commands.json", [])
    put("opening.json", dict(wave=dict(number=1, time_left=19.8), player=dict(health=15),
                             counters=dict(materials=30)))
    put("settings.json", dict(settings=dict(enemy_scaling=dict(speed=1, damage=1, health=1),
        retry_wave=False, coop_mode_toggled=False, endless_mode_toggled=False), restart=False))
    put("terminal.json", dict(phase="game_over", dead=True, victory=False, tick=99, published_at_ms=1000))
    wave = dict(wave=1, steps=2, hp=0, outcome="death", kills=1, start_cash=30)
    save_samples(tmp_path, [sample(1)])
    put("finish.json", dict(wave=1, elapsed=10, outcome="death", waves=[wave],
                            policy_steps=dict(frozen=2)))
    put("waves.jsonl", wave)
    (tmp_path/"native.log").write_text(block(1))
    return tmp_path, put


def test_death_cannot_be_counted_as_victory(one_wave):
    root, put = one_wave
    assert verify(root)["victory"] is False
    put("terminal.json", dict(phase="menu", dead=False, victory=False, tick=99, published_at_ms=1000))
    with pytest.raises(ValueError, match="terminal"):
        verify(root)


@pytest.mark.parametrize("role,target", [
    ("restart", "bridge://restart_wave"), ("restart", "/root/RetryWave/ConfirmButton"),
    ("buy", "/root/Shop/BanButton"), ("next_wave", "/root/Shop/GoButton")])
def test_hidden_retry_and_extra_wave_rejected(one_wave, role, target):
    root, put = one_wave
    put("commands.json", [[1, "shop", role, target]])
    with pytest.raises(ValueError):
        verify(root)


@pytest.fixture
def complete(one_wave):
    root, put = one_wave
    waves = [dict(wave=i, hp=20, steps=1, hits=0, kills=3, start_cash=30,
                  outcome="cleared" if i < 20 else "victory") for i in range(1, 21)]
    builds = {str(i): dict(wave=i, difficulty=5, retries=0, zone=0, endless=False, coop=False,
                           scaling=dict(health=1, damage=1, speed=1), weapons=["weapon_smg_1"],
                           items=["character_well_rounded"], character="character_well_rounded")
              for i in range(1, 20)}
    put("builds.json", builds)
    put("finish.json", dict(outcome="victory", native_victory=True, native_dead=False, elapsed=999,
                            wave=20, waves=waves, policy_steps=dict(frozen=20)))
    put("terminal.json", dict(phase="victory", dead=False, victory=True, wave=dict(number=20),
                              tick=99, published_at_ms=1000))
    save_samples(root, [sample(i) for i in range(1, 21)])
    action = dict(id="/root/Shop/GoButton", role="next_wave", enabled=True)
    (root/"shop.jsonl").write_text("\n".join(json.dumps(dict(wave=dict(number=i), phase="shop",
        selected_index=0, selected_role="next_wave", actions=[action])) for i in range(1, 20)))
    put("commands.json", [[i, "shop", "next_wave", "/root/Shop/GoButton"] for i in range(1, 20)])
    (root / "waves.jsonl").write_text("\n".join(map(json.dumps, waves)))
    (root / "native.log").write_text("".join(block(i)+block(i, 240) for i in range(1, 21))
                                     + "is_run_won\n")
    return root, put


def test_twenty_waves_need_a_positive_game_result(complete):
    root, put = complete
    assert verify(root)["victory"] is True
    put("terminal.json", dict(phase="wave_end", dead=False, victory=False, wave=dict(number=20),
                              tick=99, published_at_ms=1000))
    with pytest.raises(ValueError, match="terminal"):
        verify(root)


def test_an_old_win_marker_cannot_certify_the_next_run(complete):
    root, _ = complete
    log = root / "native.log"
    log.write_text("is_run_won\n" + log.read_text().replace("is_run_won", "is_run_lost"))
    with pytest.raises(ValueError, match="terminal"):
        verify(root)


def test_early_final_win_uses_elapsed_clock_not_the_reset_countdown(complete):
    root, put = complete
    put("terminal.json", dict(phase="victory", dead=False, victory=True, tick=3000, published_at_ms=79200,
                              wave=dict(number=20, duration=.1, time_left=0)))
    frame = dict(wave=dict(number=20, time_left=89.85, duration=90), tick=1500, published_at_ms=30000,
                 player=dict(position=dict(x=400, y=200)), combat=dict(weapon_range=440),
                 enemies=[dict(id="invoker", boss_roster=True, position=dict(x=500, y=250),
                               max_health=30000, health=29071)])
    save_samples(root, [sample(n) for n in range(1, 20)] + [dict(frame, requested=1, applied=1)])
    final = verify(root)["final_fight"]
    assert final["duration"] == 90 and final["seconds"] == 49.2
    assert final["bosses"]["invoker"]["within_weapon_range"] == 1
    assert not final["early_double_boss_clear"]
    frame["enemies"].append(dict(frame["enemies"][0], id="predator"))
    save_samples(root, [sample(n) for n in range(1, 20)] + [dict(frame, requested=1, applied=1)])
    assert verify(root)["final_fight"]["early_double_boss_clear"]


@pytest.mark.parametrize("edit", ["lost_sample", "wrong_direction", "stale_tick", "other_button", "cash"])
def test_cross_check_recorded_controls_and_native_cash(complete, edit):
    root, _ = complete
    frames = [sample(n) for n in range(1, 21)]
    if edit == "lost_sample":
        frames.pop()
    if edit == "wrong_direction":
        frames[4]["applied"] = -1
    if edit == "stale_tick":
        frames[7]["tick"] = 3
    if edit == "other_button":
        sheet = root/"shop.jsonl"
        sheet.write_text(sheet.read_text().replace("GoButton", "OtherButton", 1))
    if edit == "cash":
        log = root/"native.log"
        log.write_text(log.read_text().replace(block(3), block(3, 79)))
    save_samples(root, frames)
    with pytest.raises(ValueError):
        verify(root)


def test_changed_session_invalidates_record(complete):
    root, put = complete
    end = json.loads((root / "terminal.json").read_bytes())
    put("terminal.json", dict(end, session="different"))
    with pytest.raises(ValueError, match="session"):
        verify(root)


def test_verify_startup_order_and_no_retry_in_setup(complete):
    root, put = complete
    settings = json.loads((root/"settings.json").read_bytes())
    put("settings.json", dict(settings, auto_start=True))
    opening = json.loads((root/"opening.json").read_bytes())
    names = ["start", "character_well_rounded", "weapon_smg_1", "difficulty_5"]
    paths = ["/root/TitleScreen/Menus/MainMenu/ButtonsLeft/StartButton"] + [
        f"/root/{scene}Selection/Inventories/Inventory1/@InventoryElement@523"
        for scene in ("Character", "Weapon", "Difficulty")]
    choices = [dict(selection=name, path=path) for name, path in zip(names, paths)]
    put("opening.json", dict(opening, start_ui=names, selections=choices))
    assert verify(root)["startup_selections"] == names
    for wrong in [dict(path="/root/RetryWave/ConfirmButton"), dict(selection="difficulty_0")]:
        put("opening.json", dict(opening, start_ui=names, selections=choices[:-1]+[dict(choices[-1], **wrong)]))
        with pytest.raises(ValueError, match="startup"):
            verify(root)


@pytest.mark.parametrize("key,wrong", [
    ("retries", 1), ("difficulty", 4), ("endless", True), ("coop", True), ("zone", 1),
    ("weapons", ["weapon_smg_2"]), ("items", []), ("scaling", dict(speed=.8, damage=1, health=1))])
def test_intermediate_shop_matters(complete, key, wrong):
    root, put = complete
    builds = json.loads((root / "builds.json").read_bytes())
    builds["16"][key] = wrong
    put("builds.json", builds)
    with pytest.raises(ValueError):
        verify(root)


def test_native_repeated_wave_rejected(complete):
    root, _ = complete
    path = root / "native.log"
    path.write_text(path.read_text().replace(block(13), block(13)+block(13)))
    with pytest.raises(ValueError, match="record count"):
        verify(root)


def test_misordered_whitelisted_ui_rejected(complete):
    root, put = complete
    moves = json.loads((root / "commands.json").read_bytes())
    moves.insert(7, [6, "shop", "buy", "/root/Shop/BuyButton"])
    put("commands.json", moves)
    with pytest.raises(ValueError, match="phase"):
        verify(root)


def test_trade_report_escapes_names_and_only_includes_chosen_actions(tmp_path):
    row = dict(selected_role="buy", wave={"number": 1}, selected_index=1,
               actions=[{"choice": {"id": "item_unselected"}},
                        {"choice": {"id": "item_<unsafe>", "price": 40}}])
    path = tmp_path / "shop.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, selected_role="lock")))
    assert trades(path) == {1: ["Buy &lt;unsafe&gt; (40)"]}
