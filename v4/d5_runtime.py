"""Stage the installed Windows runtime and this checkout's bridge for one local run.

The executable and data pack are NTFS hard links, never written through. The
isolated tree remains local and must never be packaged with evaluation results.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from v4.install_mod import BROTATO_STEAM_APP_ID, MOD_DIR_NAME, install_mod


def stage(game: Path, root: Path, workshop_id: str) -> Path:
    game = game.resolve(strict=True)
    root = root.resolve()
    if root.is_relative_to(game):
        raise ValueError("The run directory must be outside the installed game")
    if not workshop_id.isascii() or not workshop_id.isdigit():
        raise ValueError("Expected the numeric Steam workshop directory of the local bridge")
    required = [game / "Brotato.exe", game / "Brotato.pck", game / "steam_api64.dll"]
    if not all(p.is_file() for p in required) or not (game / "data_Brotato").is_dir():
        raise ValueError("Missing installed Brotato runtime files")
    if game.anchor.casefold() != root.anchor.casefold():
        raise ValueError("Use a local working directory on the game volume for NTFS links")
    # Never reuse a profile or overwrite an installed package.
    root.mkdir(parents=True, exist_ok=False)
    base = root / "steamapps"
    app = base / "common" / "Brotato"
    app.mkdir(parents=True)
    for src in required + list(game.glob("vcruntime*.dll")):
        os.link(src, app / src.name)
    shutil.copytree(game / "data_Brotato", app / "data_Brotato", copy_function=os.link)
    if (game / "steam_data.json").is_file():
        shutil.copyfile(game / "steam_data.json", app / "steam_data.json")
    package = install_mod(app)
    folder = base / "workshop" / "content" / BROTATO_STEAM_APP_ID / workshop_id
    folder.mkdir(parents=True)
    target = folder / package.name
    shutil.copyfile(package, target)
    profile = root / "profile" / "Brotato"
    profile.mkdir(parents=True)
    bridge = {"is_active": True, "zip_path": target.as_posix()}
    mods = {"current_profile": "default",
            "profiles": {"default": {"mod_list": {MOD_DIR_NAME: bridge}}}}
    (profile / "mod_user_profiles.json").write_text(json.dumps(mods, indent=2), encoding="utf8")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("workshop_id")
    args = parser.parse_args()
    print(stage(args.game, args.root, args.workshop_id))
