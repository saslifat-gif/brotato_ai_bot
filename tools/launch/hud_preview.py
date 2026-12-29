"""Start one temporary, human-controlled Brotato game with the marathon HUD."""
import json
import os
from pathlib import Path

from tools.launch.obs_linux import SINK, ensure_sink
from v4.d5_loadout import LABEL
from v4.d5_runtime import stage
from v4.install_mod import find_default_game_directory
from v4.marathon_progress import progress

ROOT = Path(__file__).resolve().parents[2]


def prepare(root: Path, game: Path, settings: Path, font: Path):
    if not font.is_file():
        raise FileNotFoundError(font)
    workshop = game.parents[1] / "workshop/content/1942280/3741034628"
    if not workshop.is_dir():
        raise RuntimeError("Missing workshop slot for isolated game preview")
    app = stage(game, root, workshop.name)
    data = json.loads(settings.read_bytes())
    data["settings"].update(
        endless_mode_toggled=False, coop_mode_toggled=False,
        fullscreen=False, pause_on_focus_lost=False, mute_on_focus_lost=False,
    )
    data["settings"].setdefault("volume", {})["music"] = 0.0
    profile = root / "profile" / "Brotato" / settings.parent.name
    profile.mkdir(mode=0o700)
    (profile / "settings.json").write_text(json.dumps(data))
    won, total = progress(ROOT / "models/live-linux", LABEL)
    return app, {
        "XDG_DATA_HOME": str(root / "profile"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "SteamAppId": "1942280", "SteamGameId": "1942280",
        "PULSE_SINK": SINK,
        "BROTATO_HUD_ONLY": "1", "BROTATO_FRESH_TRAINING": "0",
        "BROTATO_EVAL_NO_RETRY": "0",
        "BROTATO_HUD_FONT": str(font),
        "BROTATO_HUD_WON": str(won), "BROTATO_HUD_TOTAL": str(total),
    }


def main():
    os.umask(0o077)
    runtime = Path(os.environ["RUNTIME_DIRECTORY"])
    game = find_default_game_directory()
    if not game:
        raise SystemExit("Brotato installation unavailable")
    ensure_sink()
    settings, = (Path.home() / ".local/share/Brotato").glob("765*/settings.json")
    app, extra = prepare(
        runtime / "play", game, settings,
        Path.home() / ".local/share/fonts/brotato-wqy-zenhei.ttc",
    )
    os.chdir(app)
    command = ["./Brotato.x86_64", "--enable-mods", "--windowed",
               "--resolution", "1920x1080", "--audio-driver", "PulseAudio"]
    with (runtime / "game.log").open("wb") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.execve(command[0], command, {**os.environ, **extra})


if __name__ == "__main__":
    main()
