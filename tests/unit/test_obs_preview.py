import json
import os
import subprocess

import pytest

from tools.launch import obs_preview


def test_private_obs_profile_only_decodes_the_composited_local_game(tmp_path):
    base = tmp_path / "preview"
    obs_preview.prepare_preview(base, "/test-feed.ts")
    if os.name == 'posix':
        assert base.stat().st_mode & 0o077 == 0
    root = base / "obs-studio"
    assert "PreviewEnabled=true" in (root / "global.ini").read_text()
    profile = root / "basic/profiles/Brotato"
    assert json.loads((profile / "service.json").read_text())["settings"] == {}
    data = json.loads((root / "basic/scenes/Brotato.json").read_text())
    source, scene = data["sources"]
    assert source["id"] == "ffmpeg_source"
    assert source["settings"]["input"] == "http://127.0.0.1:18496/test-feed.ts"
    assert source["settings"]["input_format"] == "mpegts"
    assert not source["muted"] and source["mixers"] == 1
    assert data["current_scene"] == scene["name"] == data["current_program_scene"]
    item, = scene["settings"]["items"]
    assert item["source_uuid"] == source["uuid"] and item["locked"] and item["visible"]
    with pytest.raises(FileExistsError):
        obs_preview.prepare_preview(base, "/other")


@pytest.mark.parametrize("bad", ["file:///dev/video0", "https://example.org", "//external", "/x\nfoo"])
def test_no_external_media_in_preview(tmp_path, bad):
    with pytest.raises(ValueError):
        obs_preview.prepare_preview(tmp_path / "preview", bad)


def test_capture_starts_only_when_game_and_audio_pass_validation(monkeypatch):
    calls = []

    def run(command, **kwargs):
        assert kwargs["check"]
        calls.append(command)
        if "--check" in command:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(obs_preview.sp, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        obs_preview.connect()
    assert calls[-1][-1] == "--check"
    assert all(cmd[0] != "systemd-run" for cmd in calls)


def test_existing_obs_or_livehime_is_left_alone(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected subprocess")

    monkeypatch.setattr(obs_preview.sp, "run", unexpected)
    monkeypatch.setattr(obs_preview, "active", lambda unit: unit == obs_preview.UNIT)
    obs_preview.start_preview()
    monkeypatch.setattr(obs_preview, "active", lambda unit: unit == "livehime-wine")
    with pytest.raises(SystemExit, match="Another broadcast client"):
        obs_preview.start_preview()


def test_obs_private_command_has_no_publish_or_record_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(obs_preview, "CAPTURE", tmp_path)
    (tmp_path / "route").write_text("/test")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("RUNTIME_DIRECTORY", str(tmp_path / obs_preview.RUNTIME_NAME))
    monkeypatch.setenv("DISPLAY", ":41")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "unrelated"))
    commands = []
    monkeypatch.setattr(obs_preview.os, "execl", lambda *a: commands.append(a))
    with pytest.raises(SystemExit):
        obs_preview.run_obs()
    assert not commands
    monkeypatch.setenv("DISPLAY", ":43")
    obs_preview.run_obs()
    command, = commands
    assert command[:3] == ("/usr/bin/obs", "obs", "--safe-mode")
    assert not any(arg.startswith("--start") for arg in command)
    assert obs_preview.os.environ["XDG_CONFIG_HOME"] == str(tmp_path / obs_preview.RUNTIME_NAME / "profile")


def test_private_relay_under_stop_only_loads_the_verified_card(tmp_path, monkeypatch):
    monkeypatch.setattr(obs_preview, "CAPTURE", tmp_path)
    monkeypatch.setattr(obs_preview, "ROOT", tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(obs_preview, "active", lambda u: u == obs_preview.DISPLAY)
    (tmp_path / "route").write_text("/local")
    (tmp_path / "feed.py").touch()
    root = tmp_path / "models/live-linux"
    session = root / "saved"
    (session / "match-001").mkdir(parents=True)
    (session / "match-001/status.json").write_text('{"outcome":"stop"}')
    (session / "session.json").write_text('{"state":"stop"}')
    (root / "current").write_text(session.name)
    (root / "stop.request").touch()
    commands = []
    def record(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(obs_preview.sp, "run", record)
    with pytest.raises(SystemExit, match="verified results"):
        obs_preview.start_preview(relay=True)
    assert not commands
    (root / "verified").write_text(session.name)
    obs_preview.start_preview(relay=True)
    display, relay, card = commands
    assert display == ["xdpyinfo"]
    assert "--setenv=DISPLAY=:43" in relay
    assert relay[-2:] == ["tools.launch.obs_relay", "--local"]
    assert card[-2:] == ["tools.launch.result_screen", str(session)]
    assert "play_linux" not in repr(commands)
    assert "livehime-wine" not in repr(commands)
    assert (root / "stop.request").exists()


def test_game_capture_retries_are_bounded_and_scoped_to_local_source(monkeypatch):
    calls = []
    monkeypatch.setattr(obs_preview.sp, 'run', lambda args, **kw: calls.append(args))
    obs_preview.connect(obs_preview.RELAY_UNIT)
    assert calls[-2][-1] == '--check'
    service = calls[-1]
    assert '--unit=brotato-hime-feed' in service
    assert '--property=Restart=on-failure' in service
    assert '--property=StartLimitBurst=4' in service
    assert '--property=StartLimitIntervalSec=60s' in service
    assert '--property=BindsTo=steam-display.service brotato-obs-relay.service brotato-training.service' in service
    assert service[-2:] == ['tools.launch.obs_relay', '--source']
