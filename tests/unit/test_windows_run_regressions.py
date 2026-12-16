import subprocess
from dataclasses import replace

import pytest

from brotato_ai.training.configs import load_config
from v4.env.brotato_api_env import _record_projectile_outcome
from v4.evaluate_full_run import source_status


@pytest.mark.parametrize("dead,victory", [(True, False), (False, True), (False, False)])
def test_projectile_death_requires_death(dead, victory):
    info = {"projectile_visible": True, "projectile_predicted_hazard_count": 1}
    _record_projectile_outcome(info, {"dead": dead, "victory": victory}, 2.0)
    assert info["death_after_projectile_visible"] is dead
    assert info["death_after_projectile_hazard"] is dead
    assert info["damage_after_projectile_visible"] == 2.0


def test_source_status_reports_untracked_staged_and_unstaged(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    # Use a temporary tree and a local commit without invoking user hooks.
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=disabled-hooks",
        "commit",
        "--allow-empty",
        "-m",
        "fixture",
    )
    commit, dirty = source_status(tmp_path)
    assert commit and dirty is False
    file = tmp_path / "controller.py"
    file.write_text("value = 1\n")
    assert source_status(tmp_path) == (commit, True)
    git("add", "controller.py")
    assert source_status(tmp_path) == (commit, True)
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=disabled-hooks",
        "commit",
        "-m",
        "tracked",
    )
    assert source_status(tmp_path)[1] is False
    file.write_text("value = 2\n")
    assert source_status(tmp_path)[1] is True


def test_launcher_is_import_safe_and_records_runtime_settings(tmp_path):
    from start_two_hour_learning import create_run_dir, runtime_metadata

    cfg = load_config({})
    assert runtime_metadata(cfg)["safety"] is False
    settings = runtime_metadata(
        replace(cfg, safety_shield=True, ui_build_profile="stick_melee")
    )
    assert settings["safety"] is True
    assert settings["build_profile"] == "stick_melee"
    first = create_run_dir(tmp_path)
    saved = first / "candidate_final.zip"
    saved.write_bytes(b"existing")
    second = create_run_dir(tmp_path)
    assert second != first and second.is_dir()
    assert saved.read_bytes() == b"existing"
