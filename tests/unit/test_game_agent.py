import json

import pytest

from tools.launch import decision_chat, game_agent


def state(wave, step, elapsed, **fields):
    return dict(
        wave=wave, match_steps=step, updates=step // 256, elapsed=elapsed,
        hp=30, max_hp=30, safety_overrides=step // 2, coach_focus="enemy",
        coach_lr=1e-4, outcome="training",
    ) | fields


def save(match, status, *, start=False):
    data = json.dumps(status)
    (match / "status.json").write_text(data)
    if start:
        with (match / "waves.jsonl").open("a") as f:
            f.write(data + "\n")


@pytest.mark.parametrize("wave,rate,expected", [
    (7, 1e-4, "拉开距离"), (8, 1e-4, "50%"), (9, 7.5e-5, "学习率"),
])
def test_update_uses_confirmed_settings_and_fits(wave, rate, expected, monkeypatch):
    if not decision_chat.FONT.is_file():
        monkeypatch.setattr(decision_chat, "FONT", decision_chat.BOLD)
    start = state(wave, 3000, 80)
    assert not game_agent.training_note(start, start)
    msg = game_agent.training_note(state(wave, 3600, 105, coach_lr=rate), start)
    assert "14次" in msg and expected in msg
    assert len(decision_chat.layout(msg)[1]) <= 2


def test_one_training_note_per_wave_across_restart(tmp_path, monkeypatch):
    notes = []
    monkeypatch.setattr(game_agent, "send", notes.append)
    monkeypatch.setattr(game_agent, "summarize", lambda match, wave: f"wave {wave}")
    agent = game_agent.Agent(tmp_path)
    for wave in (7, 8):
        now = 1000 * wave
        for delta in (0, 15, 25, 48):
            monkeypatch.setattr(game_agent.time, "time", lambda: now + delta)
            save(tmp_path, state(wave, now + delta * 20, now + delta), start=not delta)
            agent.poll()
            agent = game_agent.Agent(tmp_path)
    assert len(notes) == 3
    assert "29次" in notes[0]
    assert notes[1] == "wave 8"
    assert "33次" in notes[2]
    events = (tmp_path / "coach-events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [row["message"] for row in map(json.loads, events) if "message" in row] == notes


def test_coach_does_not_treat_reduced_max_hp_as_damage(tmp_path, monkeypatch):
    monkeypatch.setattr(game_agent, "send", lambda text: None)
    agent = game_agent.Agent(tmp_path)
    for step, hp, maximum, cautious in [
        (500, 45, 45, False), (524, 30, 30, False), (548, 24, 30, True),
        (572, 25, 30, False),
    ]:
        save(tmp_path, state(6, step, step / 20, hp=hp, max_hp=maximum))
        agent.poll()
        assert game_agent.read(tmp_path / "coach.json")["cautious"] is cautious


def test_missing_feed_does_not_interrupt_training_or_replay_old_wave(tmp_path, monkeypatch):
    messages = []
    def offline(text):
        raise ConnectionRefusedError()

    monkeypatch.setattr(game_agent, "send", offline)
    monkeypatch.setattr(game_agent, "summarize", lambda match, wave: f"wave {wave}")
    agent = game_agent.Agent(tmp_path)
    save(tmp_path, state(1, 1, 0), start=True)
    agent.poll()
    assert agent.pending
    assert game_agent.read(tmp_path / "coach.json")["steps"] == 1
    monkeypatch.setattr(game_agent, "send", messages.append)
    save(tmp_path, state(2, 512, 25), start=True)
    agent.poll()
    assert messages == ["wave 2"] and not agent.pending


def test_gun_purchase_uses_inventory_after_merging():
    gun = {"base_id": "weapon_smg"}
    purchase = dict(selected_role="buy", actions=[{"choice": gun}], selected_index=0)
    equipped = [dict(gun, tier=t) for t in (1, 2, 3, 2, 2, 3)]
    depart = dict(selected_role="next_wave", actions=[{}], selected_index=0,
                  build={"weapons": equipped})
    message = game_agent.decision([purchase, purchase, depart])
    assert message == "带上6把冲锋枪。2把四级、3把三级、1把二级"
    depart["build"]["weapons"] = [dict(gun, tier=2)] * 6
    assert game_agent.decision([purchase, depart]) == "6把冲锋枪都升到三级了"


def test_coach_idles_after_finish_and_picks_up_next_run(tmp_path):
    for name in ("first", "next"):
        session = tmp_path / name
        match = session / "match-001"
        match.mkdir(parents=True)
        (tmp_path / "current").write_text(name)
        (session / "session.json").write_text('{"state":"running"}')
        assert game_agent.active(tmp_path) is None
        save(match, state(1, 1, 0.04), start=True)
        assert game_agent.active(tmp_path) == match
        (session / "session.json").write_text('{"state":"victory"}')
        assert game_agent.active(tmp_path) is None


def test_training_total_requires_the_verified_parent(tmp_path):
    parent = tmp_path / "previous"
    parent.mkdir()
    match = tmp_path / "next/match-001"
    match.mkdir(parents=True)
    (match.parent/"config.json").write_text('{"continued_from":"previous","initial":"ok"}')
    (parent/"verified-game.json").write_text('{"session":"previous","total_updates":275}')
    assert game_agent.prior_updates(match) == 0
    (parent/"integrity.json").write_text('{"reload":true,"final":"wrong"}')
    assert game_agent.prior_updates(match) == 0
    (parent/"integrity.json").write_text('{"reload":true,"final":"ok"}')
    note = game_agent.training_note(state(10, 2560, 300), state(10, 2048, 275),
                                    game_agent.prior_updates(match))
    assert note == "本局训练更新10次。新档累计更新285次。"


def test_hunter_coach_uses_actual_gear_and_recent_tactics(tmp_path, monkeypatch):
    from collections import Counter
    match = tmp_path / "match-001"
    match.mkdir()
    (tmp_path / "config.json").write_text('{"character":"character_hunter"}')
    def message(weapon):
        (match/"opening.json").write_text(json.dumps(dict(
            choices=[dict(selection="difficulty_5")], weapon=[weapon])))
        return game_agent.summarize(match, 1)
    assert "穿透" in message("weapon_crossbow_1")
    assert "穿透" not in message("weapon_smg_1")
    start, now = state(6, 3000, 80), state(6, 3600, 105)
    assert "一箭" not in game_agent.training_note(now, start, tactics=Counter(pierce=1))
    assert "一箭" in game_agent.training_note(now, start, tactics=Counter(pierce=3))
    if not decision_chat.FONT.is_file():
        monkeypatch.setattr(decision_chat, "FONT", decision_chat.BOLD)
    for name in game_agent.TACTIC_NOTE:
        text = game_agent.training_note(now, start, tactics=Counter({name:10}))
        assert len(decision_chat.layout(text)[1]) <= 2


def test_guide_intro_uses_only_actual_equipment_and_fits_bubble(tmp_path, monkeypatch):
    match = tmp_path / "match-001"
    match.mkdir()
    if not decision_chat.FONT.is_file():
        monkeypatch.setattr(decision_chat, "FONT", decision_chat.BOLD)
    for (name, weapon), tip in game_agent.GUIDED_OPENINGS.items():
        (tmp_path/"config.json").write_text(json.dumps(dict(character="character_"+name)))
        def announce(gun):
            (match/"opening.json").write_text(json.dumps(dict(
                choices=[dict(selection="difficulty_5")], weapon=[gun])))
            return game_agent.summarize(match, 1)
        assert tip not in announce("weapon_smg_1")
        message = announce(f"weapon_{weapon}_1")
        assert tip in message and len(decision_chat.layout(message)[1]) <= 2


def test_bubble_reports_final_stats_after_purchasing():
    upgrade = dict(base_id="upgrade_speed", display_name="腿")
    row = dict(selected_role="upgrade_choice", actions=[{"choice":upgrade}], selected_index=0)
    done = dict(selected_role="next_wave", actions=[{}], selected_index=0,
                build={"stats":{"stat_speed":25}})
    assert game_agent.decision([row, row, done]) == "移速现为25%"


def test_bubble_uses_actual_health_bar_for_ranger(tmp_path):
    save(tmp_path, state(3, 1100, 52, hp=9, max_hp=9))
    upgrade = dict(base_id="upgrade_max_hp", display_name="心脏")
    row = dict(wave=dict(number=2), selected_role="upgrade_choice", actions=[{"choice":upgrade}], selected_index=0)
    done = dict(wave=dict(number=2), selected_role="next_wave", actions=[{}], selected_index=0,
                build={"stats":{"stat_max_hp":12}})
    (tmp_path / "shop.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(done) + "\n")
    assert game_agent.summarize(tmp_path, 3) == "第3波，生命上限现为9。"


def test_purchase_recap_includes_remaining_equipment_once(tmp_path, monkeypatch):
    if not decision_chat.FONT.is_file():
        monkeypatch.setattr(decision_chat, "FONT", decision_chat.BOLD)
    rows = [dict(wave=dict(number=17), selected_role="buy",
                 actions=[dict(choice=dict(display_name=name))], selected_index=0)
            for name in ("银质子弹", "刺猬", "异形虫", "疤痕", "疤痕")]
    (tmp_path / "shop.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert game_agent.gear_recap(tmp_path, 18, "买入银质子弹") == "上波还拿了刺猬、异形虫、疤痕×2。"
    assert not game_agent.gear_recap(tmp_path, 19, "")


def test_ignore_failed_merges_in_both_bubbles(tmp_path):
    def row(what, money, name=""):
        return dict(wave=dict(number=14), selected_role=what, counters=dict(materials=money),
                    actions=[dict(choice=dict(display_name=name))], selected_index=0)
    rows = [row("buy", 526, "树枝"), row("buy", 526, "勋章"),
            row("buy", 397, "树枝"), row("next_wave", 397)]
    (tmp_path/"shop.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert game_agent.decision(rows) == "买入勋章"
    assert not game_agent.gear_recap(tmp_path, 15, "买入勋章")


def test_show_only_items_still_locked_on_exit(tmp_path, monkeypatch):
    if not decision_chat.FONT.is_file():
        monkeypatch.setattr(decision_chat, "FONT", decision_chat.BOLD)
    def offer(name, locked):
        return dict(role="buy", choice=dict(display_name=name, locked=locked))
    rows = [dict(wave=dict(number=6), selected_role="lock", actions=[offer("背包", True)]),
            dict(wave=dict(number=6), selected_role="buy", actions=[offer("背包", True)], selected_index=0),
            dict(wave=dict(number=6), selected_role="next_wave",
                 actions=[offer("刺猬", True)]*2 + [offer("手枪", False)])]
    (tmp_path/"shop.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert game_agent.gear_recap(tmp_path, 7, "") == "上波还拿了背包。锁定了刺猬，下次进店再看。"
    assert game_agent.gear_recap(tmp_path, 7, "买入背包") == "锁定了刺猬，下次进店再看。"
