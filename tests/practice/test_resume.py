"""Carry trained specialists forward without replacing the ordinary policy."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from v4.cli import main
from v4.practice import train
from v4.practice.evaluate import load_policies
from v4.practice.runtime import atomic_json, digest, practice_checkpoints, weights
from v4.train_temporal_hierarchical import HumanAnchoredPPO, OfflineV4Env


@pytest.fixture
def completed(tmp_path):
    # Small real PPO archives with different weights for each role.
    folder = tmp_path / "first"
    folder.mkdir()
    model = HumanAnchoredPPO(
        "MlpPolicy", OfflineV4Env(), device="cpu", n_steps=64,
        policy_kwargs={"net_arch": [], "ortho_init": False},
    )
    baseline = folder / "horde_baseline.zip"
    model.save(baseline)
    hashes = {}
    for name in ("boss", "horde"):
        with torch.no_grad():
            model.policy.action_net.bias[0].add_(1)
        model.save(folder / f"{name}_final.zip")
        hashes[name] = weights(model)
    atomic_json(folder / "settings.json", {"original": digest(baseline)})
    atomic_json(folder / "integrity.json", dict(original_unchanged=True, policy_hashes=hashes))
    return folder


def test_resume_round_trip(completed, tmp_path, monkeypatch):
    paths, expected = practice_checkpoints(completed)
    before = {p: digest(p) for p in completed.iterdir()}
    output = tmp_path / "second"
    output.mkdir()
    # Stop immediately so we can compare the re-saved weights exactly.
    (output / "stop.request").touch()
    monkeypatch.setattr(
        train, "live_game", lambda out, shop: nullcontext(SimpleNamespace(ui_controller=shop))
    )
    train.run_session(output, paths, 60, None, False, expected)
    assert {p: digest(p) for p in completed.iterdir()} == before
    assert digest(output / "horde_seed.zip") == before[paths["horde"]]
    assert digest(output / "boss_baseline.zip") == before[paths["boss"]]
    assert practice_checkpoints(output)[1] == expected
    _, metadata = load_policies(output)
    assert metadata["frozen"]["sha256"] == before[paths["frozen"]]
    for name in ("boss", "horde"):
        assert metadata[name]["weights"] == expected[name]
        assert metadata[name]["weights"] != metadata["frozen"]["weights"]


@pytest.mark.parametrize("name", ["boss", "horde"])
def test_resume_rejects_swapped_weights(completed, tmp_path, monkeypatch, name):
    other = "boss" if name == "horde" else "horde"
    (completed / f"{name}_final.zip").write_bytes((completed / f"{other}_final.zip").read_bytes())
    paths, expected = practice_checkpoints(completed)
    monkeypatch.setattr(train, "live_game", lambda *args: pytest.fail("opened the game"))
    with pytest.raises(ValueError, match=f"Unexpected {name} weights"):
        train.run_session(tmp_path, paths, 60, None, False, expected)


def test_incomplete_integrity_cannot_disable_resume_checks(completed):
    atomic_json(completed / "integrity.json", dict(original_unchanged=True, policy_hashes=None))
    with pytest.raises(ValueError, match="Missing specialist"):
        practice_checkpoints(completed)


def test_missing_checkpoint_and_changed_baseline(completed):
    (completed / "horde_baseline.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen baseline"):
        practice_checkpoints(completed)
    (completed / "boss_final.zip").unlink()
    with pytest.raises(FileNotFoundError, match="boss_final"):
        practice_checkpoints(completed)


@pytest.mark.parametrize("option", ["--baseline", "--boss"])
def test_resume_rejects_conflicting_sources(option):
    assert main(["practice", "--resume-from", "first", option, "file.zip"]) == 2
