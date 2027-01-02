from datetime import datetime
from zoneinfo import ZoneInfo

from tools.launch import room_chat


def test_public_review_excludes_old_messages_usernames_and_duplicates():
    zone = ZoneInfo("Asia/Hong_Kong")
    now = int(datetime(2026, 12, 27, 22, tzinfo=zone).timestamp())
    rows = [
        {"timeline": "2026-12-27 21:59:20", "text": "old"},
        {"timeline": "2026-12-27 21:59:59", "text": " 加油！", "nickname": "private"},
        {"timeline": "bad", "text": "skip"},
    ]
    items, ref = room_chat.recent(rows, now - 8, "", now)
    assert items == ["加油！"]
    more = rows + [{"timeline": "2026-12-27 22:00:00", "text": "第几波？\u200b"}]
    items, newer = room_chat.recent(more, now - 8, ref, now)
    assert items == ["第几波？"] and ref != newer
    assert room_chat.recent(more, now - 8, newer, now)[0] == []
    assert room_chat.recent(more, now - 8, "", now + 300)[0] == []


def test_unavailable_chat_does_not_interrupt_game(monkeypatch):
    monkeypatch.setattr(room_chat, "progress", lambda: {"state": "running", "wave": 10})
    monkeypatch.setattr(room_chat, "messages", lambda: (_ for _ in ()).throw(OSError("offline")))
    assert room_chat.read_change(1, "", 0, 15) == {"state": "running", "wave": 10, "chat_unavailable": True}


def test_minimized_panel_uses_public_chat_without_capturing_obs(monkeypatch, capsys):
    import json
    from tools.launch import viewer_panel as panel

    tree = '0x73 "哔哩哔哩直播姬": ("livehime.exe" "livehime.exe")  1644x941+0+0  +138+69'
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/tmp/test-room")
    monkeypatch.setattr(panel.sp, "check_output", lambda args, **kw: tree if "-tree" in args else
                        "Map State: IsUnMapped")
    monkeypatch.setattr(panel.sp, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("capture")))
    monkeypatch.setattr(room_chat, "read_change", lambda since, prev, timeout, wave:
                        dict(viewer_text=["第几波？"], last="123-abcdef12"))
    panel.read_change("", 2, 21)
    data = json.loads(capsys.readouterr().out)
    assert data == dict(viewer_text=["第几波？"], last="123-abcdef12", panel_source="public_history")


def test_visible_panel_still_uses_the_native_window(monkeypatch):
    from tools.launch import viewer_panel as panel

    tree = '0x73 "哔哩哔哩直播姬": ("livehime.exe" "livehime.exe")  1644x941+0+0  +138+69'
    monkeypatch.setattr(panel.sp, "check_output", lambda args, **kw: tree if "-tree" in args else
                        "Map State: IsViewable")
    assert panel.bounds() == (1507, 639)


def test_floating_chat_survives_minimized_preview(monkeypatch, tmp_path):
    from tools.launch import viewer_panel as panel

    monkeypatch.setattr(panel, "RUNS", tmp_path)
    tree = ('0x73 "哔哩哔哩直播姬": ("livehime.exe" "livehime.exe")  1644x941+0+0  +138+69\n'
            '0x85 (has no name): ("livehime.exe" "livehime.exe")  320x749+0+0  +1452+251\n')
    monkeypatch.setattr(panel.sp, "check_output", lambda args, **kw: tree)
    monkeypatch.setattr(panel, "viewable", lambda win: win == 0x85)
    assert panel.layout() == (1460, 411, 304, 467)
    assert panel.bounds() == (1460, 411)
    (tmp_path / "viewer-notices-hidden").touch()
    assert panel.layout() == (1460, 411, 304, 510)
    monkeypatch.setattr(panel, "viewable", lambda win: False)
    assert panel.layout() is None


def test_detached_reader_excludes_other_or_offscreen_windows(monkeypatch):
    import pytest
    from tools.launch import viewer_panel as panel

    line = '0x85 (has no name): ("livehime.exe" "livehime.exe")  320x366+0+0  +1452+634'
    monkeypatch.setattr(panel, "viewable", lambda win: True)
    assert panel.detached(line) == (1460, 794, 304, 84)
    assert panel.detached(line, notices_hidden=True) == (1460, 794, 304, 127)
    tall = line.replace("366", "749").replace("634", "251")
    assert panel.detached(tall, notices_hidden=True) == (1460, 411, 304, 510)
    compact = line.replace("366", "558").replace("634", "442")
    assert panel.detached(compact, notices_hidden=True) == (1460, 602, 304, 319)
    for wrong in ("obs", "wine", "explorer.exe"):
        assert panel.detached(line.replace("livehime.exe", wrong)) is None
    assert panel.detached(line.replace("1452", "1710")) is None
    assert panel.detached(line.replace("366", "502")) is None
    with pytest.raises(RuntimeError, match="Ambiguous"):
        panel.detached(line + "\n" + line.replace("0x85", "0x86"))


def test_match_context_reads_only_the_linked_verified_save(tmp_path):
    import json
    from tools.launch.viewer_panel import match_context

    parent = tmp_path / "20261228-011755-sample_1"
    parent.mkdir()
    session = tmp_path / "next"
    session.mkdir()
    path = session / "config.json"
    assert match_context(session) == {}
    cfg = dict(new_match=True, character="character_demon", danger=6, continued_from=parent.name)
    path.write_text(json.dumps(cfg))
    base = dict(character="character_demon", danger=6)
    assert match_context(session) == base
    record = parent / "verified-game.json"
    summary = dict(session=parent.name, unlocked=48, five_star=["character_demon"])
    record.write_text(json.dumps(summary))
    assert match_context(session) == dict(base, clears_before=1, unlocked_before=48)
    record.write_text(json.dumps(dict(summary, session="wrong")))
    assert match_context(session) == base
    path.write_text(json.dumps(dict(cfg, continued_from="../unrelated")))
    assert match_context(session) == base


def test_chat_stays_available_while_native_menus_are_loading(tmp_path, monkeypatch, capsys):
    import base64
    import io
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tools.launch import viewer_panel

    monkeypatch.setattr(viewer_panel, "available_mib", lambda: 8192)
    monkeypatch.setattr(viewer_panel, "RUNS", tmp_path)
    monkeypatch.setattr(viewer_panel, "bubble_reader", lambda: True)
    session = tmp_path / "next"
    session.mkdir()
    (tmp_path / "current").write_text(session.name)
    (session / "config.json").write_text(json.dumps(dict(
        new_match=True, character="character_saver", danger=6)))
    (session / "session.json").write_text(json.dumps(dict(state="running")))
    loading = viewer_panel.progress()
    assert loading["state"] == "starting" and loading["bubbles"] and not loading["stale"]
    assert loading["character"] == "character_saver" and loading["danger"] == 6
    assert loading["wave"] == 0 and loading["hp"] is None and loading["hud_stats"] == {}
    # Even without a match directory, the native reader can emit a stable
    # chat frame. Use synthetic BGRX frames, no live display or network.
    with monkeypatch.context() as patch:
        patch.setattr(viewer_panel, "layout", lambda: (1460, 411, 304, 510))
        patch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
        patch.setenv("DISPLAY", ":0")
        patch.setenv("XAUTHORITY", "")
        events = []
        fake = SimpleNamespace(stdout=io.BytesIO(bytes(3 * 304 * 510 * 4) + b"last frame"),
                               terminate=lambda: events.append("terminate"),
                               communicate=lambda timeout: events.append((timeout, fake.stdout.read())))
        patch.setattr(viewer_panel.sp, "Popen", lambda *args, **kw: nullcontext(fake))
        viewer_panel.read_change("", 2, 21)
        assert events == ["terminate", (2, b"last frame")]
    header, png = capsys.readouterr().out.splitlines()
    assert json.loads(header)["state"] == "starting"
    assert base64.b64decode(png).startswith(b"\x89PNG")
    monkeypatch.setattr(room_chat, "messages", lambda: [dict(
        timeline=datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y-%m-%d %H:%M:%S"),
        text="下一局玩谁？")])
    assert room_chat.read_change(0, "", 0, 21)["viewer_text"] == ["下一局玩谁？"]
    (session / "session.json").write_text(json.dumps(dict(state="error")))
    assert viewer_panel.progress()["state"] == "error"
    (session / "session.json").write_text(json.dumps(dict(state="running")))
    match = session / "match-001"
    match.mkdir()
    (match / "status.json").write_text(json.dumps(dict(wave=1, hp=10, updates=0)))
    running = viewer_panel.progress()
    assert running["state"] == "running" and running["wave"] == 1 and running["hp"] == 10


def test_chat_waits_half_a_second_after_scrolling(monkeypatch, tmp_path, capsys):
    import io
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tools.launch import viewer_panel as panel

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XAUTHORITY", "")
    monkeypatch.setattr(panel, "layout", lambda: (1460, 602, 304, 319))
    monkeypatch.setattr(panel, "progress", lambda: dict(state="running", wave=5, stale=False,
                                                        free_mib=12000, bubbles=True))
    moving = bytes(304 * 319 * 4)
    final = b"\xff" * len(moving)
    capture = SimpleNamespace(stdout=io.BytesIO(moving * 2 + final * 3),
                              terminate=lambda: None, communicate=lambda timeout: None)

    def start_capture(args, **kwargs):
        assert args[args.index("-framerate")+1] == "4"
        assert args[args.index("-threads")+1] == "1"
        return nullcontext(capture)

    monkeypatch.setattr(panel.sp, "Popen", start_capture)
    panel.read_change("", 2, 21)
    header, _ = capsys.readouterr().out.splitlines()
    assert json.loads(header)["panel"] == panel.panel_signature(final, 304, 319)
    assert capture.stdout.tell() == len(final)*5


def test_capture_timeout_reaps_only_the_private_reader(monkeypatch, tmp_path, capsys):
    import io
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tools.launch import viewer_panel as panel

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XAUTHORITY", "")
    monkeypatch.setattr(panel, "layout", lambda: (1460, 602, 304, 319))
    monkeypatch.setattr(panel, "progress", lambda: dict(state="victory", wave=20))
    frame = bytes(304 * 319 * 4)
    events = []

    def drain(timeout=None):
        events.append(("drain", timeout))
        if timeout is not None:
            raise panel.sp.TimeoutExpired("ffmpeg", timeout)

    capture = SimpleNamespace(stdout=io.BytesIO(frame * 3), communicate=drain,
                              terminate=lambda: events.append("stop"), kill=lambda: events.append("kill"))
    monkeypatch.setattr(panel.sp, "Popen", lambda *args, **kw: nullcontext(capture))
    panel.read_change(panel.panel_signature(frame, 304, 319), 2, 21)
    assert json.loads(capsys.readouterr().out) == dict(state="victory", wave=20)
    assert events == ["stop", ("drain", 2), "kill", ("drain", None)]


def test_reader_includes_displayed_combat_stats_and_accepts_older_runs(tmp_path, monkeypatch):
    import json
    from tools.launch import viewer_panel

    monkeypatch.setattr(viewer_panel, "available_mib", lambda: 8192)
    monkeypatch.setattr(viewer_panel, "RUNS", tmp_path)
    monkeypatch.setattr(viewer_panel, "bubble_reader", lambda: True)
    (tmp_path / "current").write_text("session")
    match = tmp_path / "session" / "match-001"
    match.mkdir(parents=True)
    (match.parent / "session.json").write_text(json.dumps({"state": "running"}))
    status = dict(wave=15, hp=63, updates=54, materials=2111)
    (match / "status.json").write_text(json.dumps(status))
    assert viewer_panel.progress()["hud_stats"] == {}
    status["hud_stats"] = dict(percent_damage=126, armor=12, range=-30,
                               crit_chance=23, hp_regeneration=7)
    (match / "status.json").write_text(json.dumps(status))
    data = viewer_panel.progress()
    assert data["materials"] == 2111
    assert data["hud_stats"] == status["hud_stats"]
