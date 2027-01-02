"""All hall tests are offline. No live game, profile or installed game data."""
import shutil
import subprocess

import numpy as np
import pytest
import torch

from v4 import cli, hall


def test_common_roster_and_custom_profile(tmp_path):
    assert cli.COMMAND_MAP["hall"] == "v4.hall"
    names, profiles = hall.roster(hall.ROOT / "roster.csv", "all")
    assert len(names) >= 50
    assert profiles.shape == (len(names), 24)
    assert np.isfinite(profiles).all()
    _, selected = hall.roster(hall.ROOT / "roster.csv", "bull,one_arm,mage")
    assert selected[:, 8].tolist() == [0, 1, 6]
    path = tmp_path / "extra.csv"
    header, first, *_ = (hall.ROOT / "roster.csv").read_text().splitlines()
    row = "new_profile," + first.split(",", 1)[1]
    path.write_text(header + "\n" + row + "\n")
    assert hall.roster(path, "all")[0] == ["new_profile"]
    path.write_text(header + "\n" + row + "\n" + row)
    with pytest.raises(ValueError):
        hall.roster(path, "all")


def test_advantage_stops_at_terminal():
    rewards = torch.tensor([[1., 1.], [2., 2.]])
    done = torch.tensor([[1., 0.], [0., 1.]])
    values = torch.zeros_like(rewards)
    adv = hall.gae(rewards, done, values, torch.ones(2))
    torch.testing.assert_close(adv, torch.tensor([[1., 1 + .99*.95*2], [2.99, 2.]]))


@pytest.mark.skipif(not shutil.which("cargo"), reason="Rust toolchain not installed")
def test_rust_arena(tmp_path):
    subprocess.run(["cargo", "test", "--offline", "--locked", "--manifest-path",
                    str(hall.ROOT / "Cargo.toml"), "--target-dir", str(tmp_path)], check=True)


@pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("cargo"), reason="Requires CUDA and Rust")
def test_training_and_greedy_reload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "test.pt"
    args = ["--envs", "64", "--updates", "2", "--steps", "8", "--out", str(model)]
    with torch.random.fork_rng():
        torch.manual_seed(281)
        initial = hall.policy().state_dict()
        hall.main(args)
        saved = torch.load(model, weights_only=True, map_location="cpu")["policy"]
        assert all(t.isfinite().all() for t in saved.values())
        assert any(not torch.equal(t, initial[k]) for k, t in saved.items())
        before = model.read_bytes()
        hall.main(args + ["--weights", str(model), "--evaluate", "--character", "bull,mage"])
        assert model.read_bytes() == before
