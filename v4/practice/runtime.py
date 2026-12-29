"""Configuration and files shared by practice and single-attempt evaluation."""

import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

from v4.config import load_config


def parser(name, description):
    cli = argparse.ArgumentParser(prog="brotato-ai " + name, description=description)
    cli.add_argument(
        "--output",
        type=Path,
        help="New session directory (default: a unique directory under reports/)",
    )
    cli.add_argument(
        "--save", type=Path, help="Brotato run_v3_2.json, required with multiple profiles"
    )
    cli.add_argument(
        "--check", action="store_true", help="Test models offline without connecting to the game"
    )
    return cli


def find_save(path):
    if path is None:
        base = os.environ.get("APPDATA")
        matches = list((Path(base) / "Brotato").glob("765*/run_v3_2.json")) if base else []
        if len(matches) != 1:
            raise ValueError("Select a single Brotato profile with --save PATH")
        path = matches[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def prepare_output(path, label):
    if path is None:
        parent = Path.cwd() / "reports"
        parent.mkdir(exist_ok=True)
        prefix = datetime.now().strftime(f"{label}-%Y%m%d-%H%M%S-")
        return Path(mkdtemp(prefix=prefix, dir=parent))
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def game_config(output):
    return load_config(
        dict(
            os.environ,
            BROTATO_V4_AUTOMATE_MENUS="1",
            BROTATO_V4_SAFETY_SHIELD="1",
            BROTATO_V4_LATE_WAVE_FOCUS="1",
            BROTATO_V4_POLICY_MODE="HANDCRAFTED",
            BROTATO_V4_UI_BUILD_PROFILE="ranged_sustain",
            BROTATO_V4_COMBAT_DATASET="off" if os.environ.get("BROTATO_MARATHON")=="1" else str(output / "decisions.jsonl"),
            BROTATO_V4_UI_DATASET="off" if os.environ.get("BROTATO_MARATHON")=="1" else str(output / "shop.jsonl"),
            BROTATO_V4_RESET_TIMEOUT="90",
            BROTATO_V4_STATE_TIMEOUT="30",
        )
    )


@contextmanager
def live_game(output, shop):
    from v4.env.brotato_api_env import BrotatoApiEnv
    from v4.reward import ApiRewardEngine

    from .economy import EconomyVectorizer

    cfg = game_config(output)
    game = BrotatoApiEnv(cfg, vectorizer=EconomyVectorizer(), state_hz=24)
    try:
        game.ui_controller = shop
        game.reward_engine = ApiRewardEngine(late_wave_focus=True)
        yield game
    finally:
        try:
            game.set_training_paused(False)
        finally:
            game.close()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def practice_checkpoints(models):
    """Resolve a completed practice run. Check specialist hashes after loading."""
    paths = {
        "frozen": models / "horde_baseline.zip",
        "boss": models / "boss_final.zip",
        "horde": models / "horde_final.zip",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing practice checkpoint: {path}")
    source = json.loads((models / "settings.json").read_text())
    integrity = json.loads((models / "integrity.json").read_text())
    if integrity["original_unchanged"] is not True or digest(paths["frozen"]) != source["original"]:
        raise ValueError("Frozen baseline failed integrity verification")
    expected = integrity.get("policy_hashes")
    if not isinstance(expected, dict) or not all(expected.get(k) for k in ("boss", "horde")):
        raise ValueError("Missing specialist policy hashes")
    return paths, expected


def weights(model):
    h = hashlib.sha256()
    for param in model.policy.state_dict().values():
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str), encoding="utf8")
    tmp.replace(path)


def append_json(path, data):
    with path.open("a", encoding="utf8") as log:
        print(json.dumps(data, default=str), file=log)
