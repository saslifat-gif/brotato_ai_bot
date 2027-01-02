"""Exercise the SSH controls in a disposable home with no real services."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

fcntl = pytest.importorskip('fcntl', reason='Linux session locks, systemd and shell scripts')

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cli(tmp_path):
    bin_dir = tmp_path / ".local/bin"
    bin_dir.mkdir(parents=True)
    controller = bin_dir / "systemctl"
    controller.write_text("#!/bin/sh\nexit 3\n")
    controller.chmod(0o700)
    for executable in ("steam-session", "systemd-run"):
        script = bin_dir / executable
        script.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$HOME/service-args"\n')
        script.chmod(0o700)
    for item in (
        "brotato-ai",
        "play_linux.sh",
        "v4/live_storage.py",
        "tools/launch/obs_linux.py",
        "tools/launch/bilibili.py",
        "tools/launch/hime_window.py",
    ):
        target = tmp_path / item
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / item, target)

    def call(*args, ok=True):
        env = dict(os.environ, HOME=str(tmp_path), PATH=str(bin_dir) + ":/usr/bin:/bin")
        result = subprocess.run(
            [str(tmp_path / "brotato-ai"), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        assert (result.returncode == 0) == ok, result
        return result.stdout + result.stderr

    return call


def test_protect_existing_model(cli, tmp_path):
    assert "No verified" in cli("train", ok=False)
    latest = tmp_path / "models/live-linux/old"
    latest.mkdir()
    checkpoint = latest / "policy_final.zip"
    checkpoint.write_text("saved")
    (latest.parent / "verified").write_text("old")
    cli("train", "--games", "2")
    args = (tmp_path / "service-args").read_text().splitlines()
    assert args[-4:] == ["--games", "2", "--resume", str(checkpoint)]
    assert checkpoint.read_text() == "saved"
    assert "--unit=brotato-training.service" in args


def test_fresh_does_not_resume(cli, tmp_path):
    cli("fresh")
    args = (tmp_path / "service-args").read_text().splitlines()
    assert "--resume" not in args and "--audio" not in args
    assert args[-2:] == ["--games", "1"]


def test_one_controller_and_stop(cli, tmp_path):
    cli("status")
    runs = tmp_path / "models/live-linux"
    with (runs / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "Training active" in cli("status")
        assert "already holds" in cli("train", ok=False)
        assert not (tmp_path / "service-args").exists()
        cli("stop")
        assert (runs / "stop.request").exists()


def test_obs_does_not_go_live(cli, tmp_path):
    cli("obs")
    args = (tmp_path / "service-args").read_text().splitlines()
    assert "--setenv=DISPLAY=:41" in args and "/usr/bin/obs" in args
    assert "--startstreaming" not in args and "--startrecording" not in args
    profile = (
        tmp_path / ".config/brotato-ai/obs-studio/basic/profiles/Brotato/service.json"
    )
    assert json.loads(profile.read_text())["settings"] == {}


def test_report_counts_moves(cli, tmp_path):
    cli("status")
    runs = tmp_path / "models/live-linux"
    (runs / "current").write_text("current-session")
    folder = runs / "current-session/match-001"
    folder.mkdir(parents=True)
    rows = [
        {"wave_number": 1, "requested_action": 1, "final_action": a} for a in (1, 2)
    ]
    (folder / "decisions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "{"
    )
    assert "50.0%" in cli("report")


def test_combat_review_selects_session_and_wave_without_running_training(cli, tmp_path):
    assert "No paired" in cli("combat", ok=False)
    assert "folder name" in cli("combat", "--session", "../x", ok=False)
    assert "positive wave" in cli("combat", "--wave", "0", ok=False)
    folder = tmp_path / "models/live-linux/older/match-001"
    folder.mkdir(parents=True)
    (folder/"combat-events.jsonl").touch()
    (folder/"control-timing.jsonl").touch()
    exe = tmp_path/".venv/bin/python"
    exe.parent.mkdir(parents=True)
    exe.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    exe.chmod(0o700)
    assert cli("combat", "--session", "older", "--wave", "9").splitlines() == [
        "-m", "tools.launch.combat_review", str(folder), "--wave", "9"]
    assert not (tmp_path/"service-args").exists()


def test_credentials_require_terminal(cli, tmp_path):
    assert "interactive SSH" in cli("setup", ok=False)
    assert "needs setup" in cli("status")
    assert not (tmp_path / "service-args").exists()


def test_live_requires_settings_and_confirmation(cli, tmp_path):
    cli("status")
    runs = tmp_path / "models/live-linux"
    (runs / "model").mkdir()
    (runs / "model/policy_final.zip").touch()
    (runs / "verified").write_text("model")
    assert "setup first" in cli("live", ok=False)
    config = tmp_path / ".config/brotato-ai/bilibili.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {
                "settings": {
                    "server": "rtmp://live-push.bilivideo.com/live-bvc/",
                    "key": "fakekey",
                }
            }
        )
    )
    config.chmod(0o600)
    assert "Cancelled" in cli("live", ok=False)
    assert "fakekey" not in cli("status")
    assert not (tmp_path / "service-args").exists()


def test_hidden_entry(monkeypatch, tmp_path):
    from tools.launch import bilibili

    config = tmp_path / "private.json"
    monkeypatch.setattr(bilibili, "CONFIG", config)
    monkeypatch.setattr(bilibili.sys.stdin, "isatty", lambda: True)
    entries = iter(["rtmps://live-push.bilivideo.com/live-bvc/", "dummy?abc=123&x=3"])
    monkeypatch.setattr(bilibili.getpass, "getpass", lambda prompt: next(entries))
    bilibili.configure()
    assert config.stat().st_mode & 0o777 == 0o600
    assert bilibili.service_config()["settings"]["key"] == "dummy?abc=123&x=3"
    for invalid in [
        "https://live.bilibili.com",
        "rtmp://live.bilibili.com.invalid",
        "rtmp://bad@live.bilibili.com",
        "rtmp://[bad",
    ]:
        with pytest.raises(SystemExit):
            bilibili.validate(invalid, "dummy")


def test_room_link_is_for_viewers_only(cli, tmp_path):
    config = tmp_path / ".config/brotato-ai"
    config.mkdir(parents=True)
    (config / "room-id").write_text("12345")
    output = cli("status")
    assert "https://live.bilibili.com/12345" in output
    assert "needs setup" in output
    assert not (tmp_path / "service-args").exists()


def test_bilibili_center_is_private_and_does_not_publish(cli, tmp_path):
    browser = tmp_path / ".local/bin/chromium"
    browser.touch(mode=0o700)
    cli("center")
    args = (tmp_path / "service-args").read_text().splitlines()
    assert "--incognito" in args and "--setenv=DISPLAY=:41" in args
    assert "--startstreaming" not in args and "--no-sandbox" not in args
    assert args[-1] == "https://link.bilibili.com/p/center/index#/my-room/start-live"
    assert not (tmp_path / ".config/brotato-ai/bilibili.json").exists()
