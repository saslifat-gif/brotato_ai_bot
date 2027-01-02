"""Isolation and checkpoint tests with synthetic inputs, without Steam."""

import json
import os
from types import SimpleNamespace
from typing import ClassVar

import pytest

from v4 import live_linux
from v4.d5_runtime import stage


def test_spawner_trace_does_not_convert_disappearing_targets_into_deaths():
    s = dict(phase="combat", wave=dict(number=14, time_left=18),
             player=dict(health=55, position=dict(x=400,y=700)),
             combat=dict(weapons=[dict(range=211)]), counters=dict(materials=70, kills=111),
             enemies=[dict(id="junkie", runtime_id="46", position=dict(x=550, y=750)),
                      dict(id="spawner", runtime_id="45", position=dict(x=551,y=765))])
    r = live_linux.split_sample(s, 0)
    assert r["action"] == 0 and r["targets"] == [("46", 550, 750)] and not r["deaths"]
    s["enemies"] = []
    assert live_linux.split_sample(s, 1) is None
    assert live_linux.split_sample(s, 1, follow=True)["targets"] == []
    s["split_deaths"] = [["46", "junkie", 530, 740]]
    r = live_linux.split_sample(s, None)
    assert r["deaths"] == s["split_deaths"] and r["range"] == 211 and not r["targets"]
    s["wave"]["time_left"] = 0
    assert live_linux.split_sample(s, None) is None


def test_linux_stage_isolated(tmp_path):
    game = tmp_path / "steamapps/common/Brotato"
    for f in [
        "Brotato.x86_64",
        "Brotato.pck",
        "libsteam_api.so",
        "data_Brotato/Mono/runtime",
        "mods/other.zip",
        "steam_data.json",
    ]:
        path = game / f
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f)
    (game / "Brotato.x86_64").chmod(0o700)
    target = tmp_path / "copy"
    staged = stage(game, target, "3741034628")
    if os.name == "posix":
        assert (staged / "Brotato.x86_64").stat().st_mode & 0o100
    for file in [
        "Brotato.x86_64",
        "Brotato.pck",
        "libsteam_api.so",
        "data_Brotato/Mono/runtime",
    ]:
        assert not (staged / file).samefile(game / file)
        assert (staged / file).read_bytes() == (game / file).read_bytes()
    assert not (staged / "mods/other.zip").exists()
    (package,) = (target / "steamapps/workshop/content/1942280/3741034628").glob(
        "*.zip"
    )
    assert package.name.startswith("Lifat-BrotatoRLBridge-")
    assert not (tmp_path / "steamapps/workshop").exists()


def test_linux_profile_copies_unlocks_but_no_run(tmp_path):
    original = tmp_path / "source/765123"
    original.mkdir(parents=True)
    (original / "settings.json").write_text(
        '{"settings":{"retry_wave":true,"language":"zh"}}'
    )
    (original / "save_v3_2.json").write_text("unlocks")
    (original / "run_v3_2.json").write_text("old run")
    copy = tmp_path / "copy"
    copy.mkdir()
    path = live_linux.prepare_profile(original.parent, copy)
    assert not path.exists()
    assert (path.parent / "save_v3_2.json").read_text() == "unlocks"
    settings = json.loads((path.parent / "settings.json").read_bytes())["settings"]
    assert settings["volume"]["music"] == 0.0
    assert settings["mute_on_focus_lost"] is False
    assert settings["language"] == "zh" and settings["retry_wave"] is False
    assert (
        json.loads((original / "settings.json").read_bytes())["settings"]["retry_wave"]
        is True
    )
    assert (original / "run_v3_2.json").read_text() == "old run"


def test_ambiguous_player_stops(tmp_path):
    for user in ["7651", "7652"]:
        (tmp_path / user).mkdir()
        (tmp_path / user / "save_v3_2.json").touch()
    with pytest.raises(RuntimeError, match="one Steam"):
        live_linux.prepare_profile(tmp_path, tmp_path / "new")


def test_marathon_effects_and_music_are_enabled_only_in_playing_copy(tmp_path):
    original = tmp_path / "source/765123"
    original.mkdir(parents=True)
    settings = dict(volume=dict(ambient=.75, master=.5, music=0, sound=.5), visual_effects=False)
    (original / "settings.json").write_text(json.dumps(dict(settings=settings)))
    (original / "save_v3_2.json").write_text("progress")
    folder = tmp_path / "game"
    folder.mkdir()
    run = live_linux.prepare_profile(original.parent, folder, audio=True, new_profile=True)
    actual = json.loads(run.with_name("settings.json").read_bytes())["settings"]
    assert actual["volume"] == dict(ambient=.75, master=.5, music=.5, sound=.5)
    assert actual["visual_effects"] is True and not actual["mute_on_focus_lost"]
    assert actual["streamer_mode_tracks"] and not actual["legacy_tracks"]
    assert json.loads((original / "settings.json").read_bytes())["settings"] == settings
    assert not run.with_name("save_v3_2.json").exists()


def test_combat_measurements_skip_cleanup_and_keep_weapon_readings():
    enemy = dict(position=dict(x=14, y=17), is_elite=True, health=11, max_health=100)
    state = dict(phase="combat", player=dict(health=18, max_health=28, position=dict(x=11, y=13)),
                 wave=dict(number=11, time_left=5), enemies=[enemy, dict(enemy, dead=True)],
                 arena=dict(width=1500, height=1050), trees=[dict(x=17, y=13)],
                 turrets=[dict(x=11, y=271), dict(x=11, y=61)],
                 combat=dict(weapons=[dict(damage=3, cooldown_frames=5, ready=True)]),
                 counters=dict(kills=53, materials=72), pickups=[dict(category="material")])
    data = live_linux.combat_measurement(state)
    assert "roster_count" not in data
    state["counters"].update(roster_count=85, peak_roster=100, observed_arrivals=291)
    for recorded in (live_linux.combat_measurement(state), live_linux.closing_sample(state)):
        assert recorded["roster_count"] == 85 and recorded["peak_roster"] == 100
        assert recorded["observed_arrivals"] == 291
    assert data["nearest"] == 5 and data["elites"][0]["hp"] == 11
    assert data["turrets"] == 2 and data["nearest_turret"] == 48
    assert len(data["tower_offsets"]) == 2
    assert sum(x*x for x in data["tower_offsets"][0]) == 48**2
    assert data["trees"] == 1 and data["nearest_tree"] == 6
    assert (data["x"], data["y"], data["width"], data["height"]) == (11, 13, 1500, 1050)
    assert data["drops"] == 1 and data["wallet"] == 72 and data["enemies"] == 1
    assert data["weapons"][0]["damage"] == 3
    assert len(data["nearby"]) == 1 and data["nearby"][0]["dx"] == 3
    assert data["nearby_materials"] == []
    state["pickups"] = [dict(category="material", position=dict(x=15,y=21), material_value=2),
                        dict(category="material", position=dict(x=719,y=769))]
    state["enemies"] = [enemy]*14
    sample = live_linux.combat_measurement(state)
    assert len(sample["nearby"]) == 12
    assert len(sample["reserve"]) == 2
    assert sample["material_field"] == [[4,8,2],[708,756,1]]
    assert sample["nearby_materials"] == [[4, 8, 2]]
    blast = dict(id="res://projectiles/explosion.tscn", position=dict(x=15,y=21),
                 owner_id="character_bull")
    state["projectiles"] = [blast]*5 + [dict(blast, hostile=False), dict(blast, id="enemy_shot"),
                                        dict(blast, dead=True), dict(blast, position=dict(x=620,y=90))]
    sample = live_linux.combat_measurement(state)
    assert sample["nearby_shots"] == 6 and sample["nearby_explosions"] == 5
    assert sample["explosion_sources"] == ["character_bull"]*4
    assert len(sample["incoming"]) == 1 and sample["incoming"][0]["damage"] is None
    assert sample["incoming"][0]["vx"] is None
    state["projectiles"] = [dict(blast, id="enemy_shot", runtime_id="91",
                                 velocity={"x": -140, "y": 345}, radius=17,
                                 damage=20, observed_damage=9)]*9
    sample = live_linux.combat_measurement(state)
    assert len(sample["incoming"]) == 6 and sample["incoming"][0]["damage"] == 9
    assert [sample["incoming"][0][k] for k in ("dx", "dy", "vx", "vy", "radius")] == [4, 8, -140, 345, 17]
    assert live_linux.combat_measurement(dict(state, phase="shop")) is None
    state["wave"]["time_left"] = 0
    assert live_linux.combat_measurement(state) is None


def test_soldier_firing_window_requires_one_target_for_a_ready_gun():
    guns = [dict(range=300, ready=True), dict(range=500, ready=False),
            dict(range=500, ready=True, is_reloading=True)]
    enemy = dict(position=dict(x=400, y=500))
    state = dict(combat=dict(character_id="character_soldier", weapons=guns),
                 player=dict(position=dict(x=100, y=100)), enemies=[enemy])
    assert live_linux.firing_window(state) == (2, 0)
    assert live_linux.firing_window(dict(state, enemies=[dict(enemy, dead=True)])) == (0, 0)
    state["enemies"].append(dict(position=dict(x=100, y=200)))
    assert live_linux.firing_window(state) == (3, 1)
    del guns[0]["ready"]
    assert live_linux.firing_window(state) == (None, None)
    assert live_linux.firing_window({}) == (None, None)


def test_slow_breakdown_keeps_thread_cpu_separate_from_the_wall_intervals():
    marks = (1_000, 100_000, 102_000, 352_000, 355_000, 30_355_000)
    report = live_linux.slow_stages(marks, 30_356_000, 436_000)
    assert report.pop("thread_cpu_us") == 435
    assert report["status_us"] == 30_000 and report["rollout_us"] == 250
    assert sum(report.values()) == 30256


def test_control_timing_matches_command_and_keeps_game_and_trainer_clocks_separate():
    a = dict(session="x", tick=10, sequence=21, phase="combat", wave=dict(number=6),
             bridge_eligible_at_ms=990, published_at_ms=1000, physics_frame=45, physics_hz=60,
             counters=dict(roster_count=90), combat=dict(move_speed=522, move_speed_source="wave_speed_prior"))
    b = dict(a, tick=11, sequence=22, action_timing=[0, 46, 1015, 47, 1026],
             published_at_ms=1042, physics_frame=48)
    info = dict(sent_sequence=22, applied_action=0, decision_us=2001, decision_to_wire_us=2532)
    t = live_linux.control_timing(a, b, info, 512)
    assert t["read_ms"] - t["published_ms"] == 26 and t["read_frame"] == 47
    assert t["action"] == 0 and t["enemies"] == 90 and t["speed"] == 522
    assert t["wallet"] is None and t["next_wallet"] is None
    income = live_linux.control_timing(
        dict(a, counters=dict(materials=834, kills=8), combat_event_seq=301),
        dict(b, counters=dict(materials=859, kills=9), combat_event_seq=307),
        dict(info, hazard_applied_risk=0.25, hazard_requested_risk=0.75), 512)
    assert (income["wallet"], income["next_wallet"]) == (834, 859)
    assert (income["event_seq"], income["next_event_seq"]) == (301, 307)
    assert (income["risk"], income["requested_risk"]) == (0.25, 0.75)
    assert (income["kills"], income["next_kills"]) == (8, 9)
    assert t["speed_source"] == "wave_speed_prior"
    assert t["prediction_us"] == 512 and t["decision_us"] == 2001
    first = dict(a, player=dict(position=dict(x=90., y=40.)))
    last = dict(b, player=dict(position=dict(x=90., y=32.)),
                action_timing=[0, 46, 1015, 47, 1015, True, True])
    sample = live_linux.control_timing(first, last, info, 512)
    assert sample["early"] and sample["in_physics"] and sample["dy"] == -8.
    for change in (dict(phase="shop"), dict(wave=dict(number=7)), dict(session="y"),
                   dict(sequence=23), dict(action_timing=None), dict(physics_frame=46),
                   dict(action_timing=[4, 46, 1015, 47, 1026]),
                   dict(action_timing=[0, 46, 999, 47, 1026])):
        assert live_linux.control_timing(a, dict(b, **change), info, 512) is None


def test_net_regain_ignores_level_hp_restart_and_shop():
    a = dict(phase="combat", wave=dict(number=3), player=dict(health=30, max_health=40))
    b = dict(a, player=dict(health=34, max_health=41))
    assert live_linux.hp_gain(a, b) == 3
    assert live_linux.hp_gain(b, a) == 0
    assert live_linux.hp_gain(a, dict(b, phase="shop")) == 0
    assert live_linux.hp_gain(a, dict(b, wave=dict(number=4))) == 0


def test_overlap_counts_distinct_actors_once_even_with_no_net_loss():
    item = dict(time=300, runtime_id="a", id="pursuer")
    before = dict(phase="combat", session="game", player=dict(health=30, max_health=30),
                  wave=dict(number=7), contacts=[item], published_at_ms=336)
    new = dict(item, time=348)
    after = dict(before, contacts=[item, new, new, dict(new, runtime_id="b")],
                 published_at_ms=369, tick=10)
    event = live_linux.contact_sample(before, after)
    assert event["contacts"] == [new, dict(new, runtime_id="b")]
    assert event["hp_before"] == event["hp_after"] == 30
    assert live_linux.contact_sample(after, after) is None
    for changes in (dict(phase="shop"), dict(wave=dict(number=8)), dict(session="other")):
        assert live_linux.contact_sample(before, dict(after, **changes)) is None


def test_damage_trace_excludes_shop_and_max_hp_drops():
    before = dict(phase="combat", player=dict(health=30, max_health=30),
                  combat=dict(weapons=[dict(ready=True, damage=216), dict(ready=False, damage=92),
                                       dict(ready=True, damage=99, is_reloading=True)]),
                  wave=dict(number=8, time_left=17), enemies=[
                      dict(position=dict(x=x, y=0)) for x in range(12, 0, -1)])
    after = dict(before, player=dict(health=22, max_health=30, position=dict(x=21, y=134)),
                 contacts=[dict(id="enemy_projectile", time=611)], published_at_ms=644, tick=14)
    trace = live_linux.damage_event([(before, 3)], after)
    assert trace["lost"] == 8 and trace["wave"] == 8
    assert trace["tick"] == 14 and trace["time"] == 644
    assert trace["contacts"] == after["contacts"] and trace["position"] == dict(x=21, y=134)
    assert trace["frames"][0]["enemy_count"] == 12
    assert trace["frames"][0]["ready_count"] == 1
    assert trace["frames"][0]["ready_damage"] == 216
    assert len(trace["frames"][0]["enemies"]) == 6
    assert trace["frames"][0]["enemies"][0]["position"]["x"] == 1
    assert not live_linux.damage_event([(before, 3)], dict(after, wave=dict(number=9)))
    assert not live_linux.damage_event([(before, 3)], dict(after, phase="shop"))
    after["player"]["max_health"] = 22
    assert not live_linux.damage_event([(before, 3)], after)


@pytest.mark.parametrize("limit,outcome", [(2, "budget"), (0, "death")])
def test_training_budget_uses_match_steps(tmp_path, monkeypatch, limit, outcome):
    monkeypatch.setattr(live_linux, "RUNS", tmp_path)

    class Game:
        last_state: ClassVar[dict] = {
            "phase": "combat",
            "wave": {"number": 1},
            "player": {"health": 1},
            "combat": {"weapons": [{"id": "weapon_smg_1"}], "hud_stats": {"percent_damage": 126}},
        }
        calls = 0

        def reset(self):
            return 1, {}

        def step(self, a):
            self.calls += 1
            self.last_state["dead"] = self.calls == 3
            return 0, 1, self.last_state["dead"], False, {"safety_overridden": False}

    class Agent:
        steps = 512
        updates = 2

        def predict(self, x):
            return (1, None, None)

        def observe(self, *args):
            self.steps += 1

    menu = SimpleNamespace(
        setup_views={"DifficultySelection": {"build": Game.last_state["combat"]}},
        character="character_well_rounded",
        starts=[],
    )
    game = Game()
    assert live_linux.train(game, menu, Agent(), tmp_path, limit) == outcome
    assert game.calls == (limit or 3)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["outcome"] == outcome
    assert status["hud_stats"] == {"percent_damage": 126}


def test_obs_targets_only_the_training_window(tmp_path):
    from tools.launch.obs_linux import prepare

    prepare(tmp_path)
    root = tmp_path / "obs-studio/basic"
    assert "PreviewEnabled=false" in (root.parent / "global.ini").read_text()
    scene = json.loads((root / "scenes/Brotato.json").read_text())
    assert {s["id"] for s in scene["sources"]} == {
        "xcomposite_input",
        "scene",
        "pulse_output_capture",
    }
    audio = scene["sources"][2]
    assert audio["settings"] == {"device_id": "brotato_ai_live.monitor"}
    assert scene["sources"][1]["settings"]["items"][1]["source_uuid"] == audio["uuid"]
    source = scene["sources"][0]
    assert source["settings"]["capture_window"].split("\r\n") == [
        "0",
        "Brotato AI Training",
        "Godot_Engine",
    ]
    assert scene["sources"][1]["settings"]["items"][0]["source_uuid"] == source["uuid"]
    settings = (root / "profiles/Brotato/basic.ini").read_text().splitlines()
    for setting in (
        "BaseCX=1920",
        "BaseCY=1080",
        "OutputCX=1920",
        "OutputCY=1080",
        "FPSCommon=60",
        "VBitrate=6000",
        "x264Settings=keyint=120",
    ):
        assert setting in settings
    service = root / "profiles/Brotato/service.json"
    assert json.loads(service.read_text())["settings"] == {}
    service.write_text("preserve custom configuration")
    prepare(tmp_path)
    assert service.read_text() == "preserve custom configuration"


def test_session_gc_restores_collections_on_exit(monkeypatch):
    calls = []
    monkeypatch.setattr(live_linux, "gc", SimpleNamespace(
        get_freeze_count=lambda: 1 if calls else 0,
        collect=lambda: calls.append("collect"),
        freeze=lambda: calls.append("freeze"),
        unfreeze=lambda: calls.append("unfreeze")))
    with pytest.raises(RuntimeError):
        with live_linux.session_gc():
            with live_linux.session_gc():
                assert calls == ["collect", "freeze"]
            raise RuntimeError("match interrupted")
    assert calls == ["collect", "freeze", "unfreeze"]


def test_checkpoint_rotation(monkeypatch):
    seen = []

    def record(self, tag):
        seen.append(tag)

    monkeypatch.setattr(live_linux.Learner, "save", record)
    learner = object.__new__(live_linux.LiveLearner)
    for tag in ("000256", "001280", "final"):
        learner.save(tag)
    assert seen == ["latest", "latest", "final"]


def test_live_actor_does_not_pause_or_mix_rollouts(monkeypatch):
    import threading
    import torch

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.choice = torch.nn.Parameter(torch.tensor(4.))

        def set_training_mode(self, enabled):
            self.train(enabled)

        def obs_to_tensor(self, obs):
            return (obs,)

        def forward(self, obs):
            return self.choice, None, None

    def setup(self):
        self.model = SimpleNamespace(policy=Actor())
        self.steps = 256
        self.updates = 0

    monkeypatch.setattr(live_linux.Learner, "__init__", setup)
    agent = live_linux.ContinuousLearner()
    running, release = threading.Event(), threading.Event()

    def update(obs, end):
        with torch.no_grad():
            agent.model.policy.choice.fill_(7.)
        running.set()
        assert release.wait(timeout=5)
        assert obs == [8.] and not end
        agent.updates += 1

    agent.train_rollout = update
    x = [8.]
    try:
        agent.commit_rollout(x, False, None)
        assert running.wait(timeout=5)
        x[0] = 10.
        assert not agent.ready()
        frozen = agent.predict(x)
        assert frozen[0] == 4
        release.set()
        agent.observe(x, frozen, 0., x, False, None)
        assert agent.inference_only == 1 and agent.steps == 256
        assert agent.ready(wait=True) and agent.pending is None and agent.updates == 1
        assert agent.predict(x)[0] == 7
    finally:
        release.set()
        agent.close()


def test_hud_preview_has_stats_without_training_or_save_access(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from tools.launch import hud_preview

    game = tmp_path / "steamapps/common/Brotato"
    for name in ["Brotato.x86_64", "Brotato.pck", "libsteam_api.so", "data_Brotato/Mono/runtime"]:
        file = game / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    (tmp_path / "steamapps/workshop/content/1942280/3741034628").mkdir(parents=True)
    settings = tmp_path / "765123/settings.json"
    settings.parent.mkdir()
    settings.write_text('{"settings":{"endless_mode_toggled":true}}')
    (settings.parent / "run_v3_2.json").write_text("in progress")
    font = tmp_path / "test.ttc"
    font.touch()
    monkeypatch.setattr(hud_preview, "progress", lambda root, roster: (3, 50))
    root = tmp_path / "manual"
    app, env = hud_preview.prepare(root, game, settings, font)
    assert env["BROTATO_HUD_ONLY"] == "1"
    assert env["BROTATO_FRESH_TRAINING"] == "0"
    assert env["BROTATO_HUD_WON"] == "3" and env["BROTATO_HUD_TOTAL"] == "50"
    assert env["BROTATO_HUD_FONT"] == str(font)
    assert app != game
    with ZipFile(next((app / "mods").glob("*.zip"))) as package:
        hud = package.read(next(name for name in package.namelist()
                                if name.endswith("/marathon_hud.gd"))).decode()
        fields = hud.split("const FIELDS = ", 1)[1].split("var title_font", 1)[0]
        entries = json.loads(fields)
        keys = {key for _, key, _ in entries}
        assert len(entries) == len(keys) == 12
        assert {"crit_chance", "range", "hp_regeneration"} <= keys
    profile = root / "profile/Brotato/765123"
    assert not (profile / "run_v3_2.json").exists()
    data = json.loads((profile / "settings.json").read_text())["settings"]
    assert data["volume"]["music"] == 0
    assert not data["endless_mode_toggled"]
    assert json.loads(settings.read_text())["settings"]["endless_mode_toggled"]


def test_empty_profile_keeps_settings_without_progress(tmp_path):
    source = tmp_path / "original/765123"
    source.mkdir(parents=True)
    (source / "settings.json").write_text('{"settings":{"language":"zh"}}')
    (source / "save_v3_2.json").write_text("progress")
    (source / "run_v3_2.json").write_text("unfinished")
    dest = tmp_path / "isolated"
    dest.mkdir()
    run = live_linux.prepare_profile(source.parent, dest, new_profile=True)
    assert [p.name for p in run.parent.iterdir()] == ["settings.json"]
    assert (source / "save_v3_2.json").read_text() == "progress"
    assert (source / "run_v3_2.json").read_text() == "unfinished"


def test_new_profile_uses_danger_zero_only(tmp_path):
    controls = [
        dict(button=True, enabled=True, item=f"difficulty_{level}",
             path=f"/root/DifficultySelection/Inventories/@InventoryElement@{level}")
        for level in (0, 5)
    ]
    for blank, expected in ((True, "difficulty_0"), (False, "difficulty_5")):
        menu = live_linux.D5Menu(tmp_path / "run", tmp_path,
                                 new_profile=blank, from_difficulty=False)
        menu.starts = [{"selection": s} for s in ("start", menu.character, "weapon_smg_1")]
        state = {"ui": {"opening": controls}, "scene": "DifficultySelection"}
        assert menu.next_setup_choice(state)["selection"] == expected


def test_bubble_summarizes_selected_actions_only():
    from tools.launch.run_bubbles import decision

    def choice(role, item):
        return dict(selected_role=role, selected_index=1, actions=[
            {"choice": {"display_name": "ignored"}}, {"choice": item}
        ])

    gun = choice("buy", {"base_id": "weapon_smg", "display_name": "冲锋枪"})
    upgrade = choice("upgrade_choice", {"base_id": "upgrade_ranged_damage",
                                        "display_name": "肩膀"})
    assert decision([upgrade, gun, choice("reroll", {}), gun]) == "买入2把冲锋枪，提升远程伤害"
