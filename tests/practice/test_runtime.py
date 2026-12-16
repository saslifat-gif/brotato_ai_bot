"""Checks for both game modes that need no Windows account or running game."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from v4.cli import main
from v4.practice.evaluate import SingleRun, classify
from v4.practice.runtime import find_save, game_config, prepare_output
from v4.practice.shop import PracticeShop


def test_import_has_no_setup_side_effects(tmp_path):
    root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, [root, root / "src"]))
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
    )
    env.pop("APPDATA", None)
    code = """
import os, sys
from pathlib import Path
cwd=Path.cwd()
stream=sys.stdout
before={k:v for k,v in os.environ.items() if k.startswith("BROTATO")}
import v4.practice.train, v4.practice.evaluate
assert before=={k:v for k,v in os.environ.items() if k.startswith("BROTATO")}
assert Path.cwd()==cwd and sys.stdout is stream
assert not list(cwd.iterdir())
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)


@pytest.mark.parametrize("command", ["practice", "attempt"])
def test_cli_help_needs_no_installation(command, monkeypatch, capsys):
    monkeypatch.delenv("APPDATA", raising=False)
    original = sys.argv
    assert main([command, "--help"]) == 0
    assert "--check" in capsys.readouterr().out
    assert sys.argv is original


def test_runtime_paths_are_per_session(tmp_path, monkeypatch):
    monkeypatch.setenv("BROTATO_V4_AUTOMATE_MENUS", "0")
    out = prepare_output(tmp_path / "practice", "practice")
    cfg = game_config(out)
    assert cfg.automate_menus and cfg.safety_shield and cfg.late_wave_focus
    assert os.environ["BROTATO_V4_AUTOMATE_MENUS"] == "0"
    assert cfg.ui_decision_log == out / "shop.jsonl"
    (out / "status.json").write_text("old")
    with pytest.raises(FileExistsError):
        prepare_output(out, "practice")
    assert (out / "status.json").read_text() == "old"


def test_explicit_save_or_one_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    for profile in ["7651", "7652"]:
        path = tmp_path / "Brotato" / profile / "run_v3_2.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    with pytest.raises(ValueError, match="--save"):
        find_save(None)
    assert find_save(path) == path


def test_practice_and_scoring_handle_death_differently():
    confirm = dict(
        role="restart",
        name="ConfirmButton",
        id="/root/UI/RetryWave/Menu/ConfirmButton",
        enabled=True,
    )
    cancel = dict(
        role="restart", name="CancelButton", id="/root/UI/RetryWave/Menu/CancelButton", enabled=True
    )
    state = dict(
        phase="game_over",
        victory=False,
        wave=dict(number=14),
        ui=dict(actions=[confirm, cancel]),
        counters=dict(materials=0),
    )
    practice = PracticeShop()
    attempt = SingleRun()
    assert attempt.decide(state) == cancel
    assert practice.decide(state) == confirm
    confirm["enabled"] = False
    assert practice.decide(state) is None
    practice.reset_episode()
    confirm["enabled"] = True
    assert practice.decide(state) == confirm
    state["ui"]["actions"] = [
        dict(name="RestartButton", id="/root/EndRun/RestartButton", role="restart", enabled=True)
    ]
    assert attempt.decide(state)["name"] == "RestartButton"
    attempt.active = True
    assert attempt.decide(state) is None


@pytest.mark.parametrize(
    "n,phase,after,dead,won,expected",
    [
        (9, "game_over", 9, True, False, "death"),
        (19, "combat", 20, False, False, "clear"),
        (20, "shop", 20, False, False, "wave_20_clear"),
        (20, "combat", 21, False, False, "wave_20_clear"),
        (20, "game_over", 20, True, False, "death"),
        (20, "victory", 20, False, True, "victory"),
        (20, "combat", 20, False, False, "interrupted"),
    ],
)
def test_outcome(n, phase, after, dead, won, expected):
    assert (
        classify(n, dict(phase=phase, wave=dict(number=after), dead=dead, victory=won)) == expected
    )
