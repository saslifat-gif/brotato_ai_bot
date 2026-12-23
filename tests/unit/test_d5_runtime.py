"""Keep runs separate from the installation, workshop content and normal saves."""
import json
from zipfile import ZipFile

import pytest

from v4.d5_runtime import stage
from v4.install_mod import MOD_DIR_NAME


@pytest.fixture
def local_game(tmp_path):
    game = tmp_path / "installed" / "steamapps" / "common" / "Brotato"
    for name in ("Brotato.exe", "Brotato.pck", "steam_api64.dll", "vcruntime140.dll",
                 "data_Brotato/Mono/config", "mods/existing.zip", "steam_data.json"):
        path = game / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    return game


def test_fresh_runtime_only_loads_the_bridge(local_game, tmp_path):
    def before_launch():
        return {p.relative_to(tmp_path / "installed"): p.read_bytes()
                for p in (tmp_path / "installed").rglob("*") if p.is_file()}
    original = before_launch()
    folder = tmp_path / "fresh"
    app = stage(local_game, folder, "123")
    for name in ("Brotato.exe", "Brotato.pck", "data_Brotato/Mono/config"):
        assert (app / name).samefile(local_game / name)
    assert not (app / "mods/existing.zip").exists()
    profile = json.loads((folder / "profile/Brotato/mod_user_profiles.json").read_bytes())
    mods = profile["profiles"][profile["current_profile"]]["mod_list"]
    assert list(mods) == [MOD_DIR_NAME]
    assert mods[MOD_DIR_NAME]["is_active"] is True
    archive, = (folder / "steamapps/workshop/content/1942280/123").glob("*.zip")
    assert archive.as_posix() == mods[MOD_DIR_NAME]["zip_path"]
    with ZipFile(archive) as zip_file:
        root = "mods-unpacked/" + MOD_DIR_NAME
        version = json.loads(zip_file.read(root + "/manifest.json"))["version_number"]
        assert ('const MOD_VERSION := "'+version+'"') in zip_file.read(root + "/bridge.gd").decode()
    assert before_launch() == original
    with pytest.raises(FileExistsError):
        stage(local_game, folder, "123")


def test_bad_destination_rejected(local_game, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        stage(local_game, local_game / "subdir", "123")
    with pytest.raises(ValueError, match="numeric"):
        stage(local_game, tmp_path / "fresh", "../123")
    assert not (tmp_path / "fresh").exists()
