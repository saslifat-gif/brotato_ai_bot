"""Native OBS preview for the private, composited game feed. No publishing."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
import uuid

from tools.launch.obs_linux import prepare

CAPTURE = Path.home() / ".local/share/brotato-livehime/capture"
UNIT = "brotato-obs-preview"
RELAY_UNIT = "brotato-obs-relay"
ROOT = Path(__file__).resolve().parents[2]
DISPLAY = "livehime-display"
RUNTIME_NAME = "brotato-native-preview"


def prepare_preview(base, route, *, relay=False):
    if not re.fullmatch(r"/[A-Za-z0-9._/-]+", route) or route.startswith("//"):
        raise ValueError("Expected a private local feed path")
    base.mkdir(mode=0o700, parents=True, exist_ok=False)
    prepare(base)
    root = base / "obs-studio"
    ini = root / "global.ini"
    ini.write_text(ini.read_text().replace("PreviewEnabled=false", "PreviewEnabled=true"))
    path = root / "basic/scenes/Brotato.json"
    data = json.loads(path.read_text())
    scene = next(s for s in data["sources"] if s["id"] == "scene")
    # The feed already includes the isolated stereo game bus and coach.
    source = {
        "id": "ffmpeg_source", "versioned_id": "ffmpeg_source",
        "name": "Brotato + Coach", "uuid": str(uuid.uuid4()),
        "mixers": 1, "volume": 1.0, "muted": False,
        "settings": {
            "is_local_file": False, "input_format": "mpegts",
            "input": ("http://127.0.0.1:18497" if relay else "http://127.0.0.1:18496") + route,
            "restart_on_activate": True, "close_when_inactive": True,
            "clear_on_media_end": False, "reconnect_delay_sec": 2,
            "buffering_mb": 1, "hw_decode": False,
            "ffmpeg_options": "analyzeduration=1000000 probesize=2000000",
        },
    }
    item = scene["settings"]["items"][0]
    item.update(name=source["name"], source_uuid=source["uuid"])
    scene["settings"] = {"items": [item], "id_counter": 1}
    data["sources"] = [source, scene]
    path.write_text(json.dumps(data, indent=2))


def active(unit):
    return sp.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0


def start_preview(*, relay=False):
    """Open native OBS on the separate display. A relay only sends to loopback."""
    unit = RELAY_UNIT if relay else UNIT
    runtime_name = RELAY_UNIT if relay else RUNTIME_NAME
    if active(unit):
        print("Local OBS relay is already running." if relay else "Native OBS preview is already open on :43.")
        return
    if any(active(u) for u in ("livehime-wine", "brotato-cast", "brotato-obs",
                               UNIT if relay else RELAY_UNIT, "brotato-hime-feed", "brotato-results")):
        raise SystemExit("Another broadcast client is open. No changes made.")
    if not (CAPTURE / "route").is_file() or not (CAPTURE / "feed.py").is_file():
        raise SystemExit("The local game feed is unavailable.")
    runs = ROOT / "models/live-linux"
    session = None
    if (runs / "current").is_file():
        folder = (runs / (runs / "current").read_text().strip()).resolve()
        if folder.parent == runs and (folder / "match-001/status.json").is_file():
            session = folder
    training = active("brotato-training")
    if relay and not training:
        if (not session or not (runs / "verified").is_file()
                or session.name != (runs / "verified").read_text().strip()
                or json.loads((session / "session.json").read_bytes())["state"] not in {"victory", "death", "stop"}):
            raise SystemExit("No active game or verified results card for the local relay.")
    runtime = Path(os.environ["XDG_RUNTIME_DIR"])
    common = ["systemd-run", "--user", "--collect"]
    if not active(DISPLAY):
        sp.run([*common, f"--unit={DISPLAY}", f"--property=RuntimeDirectory={DISPLAY}",
                "--property=RuntimeDirectoryMode=0700", str(CAPTURE.parent / "display")], check=True)
    env = dict(DISPLAY=":43", XAUTHORITY=str(runtime / DISPLAY / "auth"),
               QT_QPA_PLATFORM="xcb", DRI_PRIME="pci-0000_01_00_0", vblank_mode="0",
               VK_DRIVER_FILES="/usr/share/vulkan/icd.d/nouveau_icd.json")
    for _ in range(60):
        if not sp.run(["xdpyinfo"], env=dict(os.environ, **env), timeout=2,
                      stdout=sp.DEVNULL, stderr=sp.DEVNULL).returncode:
            break
        time.sleep(.15)
    else:
        raise SystemExit("Private preview display did not open.")
    target = ["tools.launch.obs_relay", "--local"] if relay else ["tools.launch.obs_preview", "--run"]
    private_output = [] if relay else ["--property=StandardOutput=null", "--property=StandardError=null"]
    sp.run([*common, f"--unit={unit}", f"--property=BindsTo={DISPLAY}.service",
            f"--property=After={DISPLAY}.service", f"--working-directory={ROOT}",
            f"--property=RuntimeDirectory={runtime_name}", "--property=RuntimeDirectoryMode=0700",
            *private_output,
            *(f"--setenv={k}={v}" for k, v in env.items()),
            sys.executable, "-m", *target], check=True)
    if training and not active("brotato-hime-feed") and not active("brotato-results"):
        connect(unit)
    if session and (training or relay) and not active("brotato-results"):
        sp.run([*common, "--unit=brotato-results", f"--working-directory={ROOT}",
                f"--property=BindsTo={unit}.service", sys.executable, "-m",
                "tools.launch.result_screen", str(session)], check=True)
    if relay:
        print("OBS is sending to a local input for LiveHime. No public broadcast was requested.")
    else:
        print("Native OBS preview requested on :43. No streaming or recording requested.")


def run_obs():
    private = Path(os.environ["XDG_RUNTIME_DIR"]) / RUNTIME_NAME
    if os.getenv("RUNTIME_DIRECTORY") != str(private) or os.getenv("DISPLAY") != ":43":
        raise SystemExit("Use the dedicated preview service.")
    base = private / "profile"
    prepare_preview(base, (CAPTURE / "route").read_text().strip())
    os.environ["XDG_CONFIG_HOME"] = str(base)
    os.execl("/usr/bin/obs", "obs", "--safe-mode", "--disable-shutdown-check",
             "--disable-missing-files-check", "--profile", "Brotato", "--collection", "Brotato",
             "--scene", "Brotato")


def connect(receiver=UNIT):
    if receiver not in (UNIT, RELAY_UNIT):
        raise ValueError("Unknown OBS service")
    for unit in ("brotato-training", receiver, "steam-display"):
        sp.run(["systemctl", "--user", "is-active", "--quiet", unit], check=True)
    feed = [sys.executable, str(CAPTURE / "feed.py")]
    sp.run([*feed, "--check"], cwd=CAPTURE, check=True)
    folder = CAPTURE
    if receiver == RELAY_UNIT:
        folder = ROOT
        feed = [sys.executable, "-m", "tools.launch.obs_relay", "--source"]
    # OBS can exhaust its reconnects if the local capture exits on frame lag.
    # Revalidate the game and audio on each restart. Explicit stops and end
    # of the bound match still stop this source, and never restart OBS itself.
    sp.run(["systemd-run", "--user", "--collect", "--unit=brotato-hime-feed",
            "--property=Restart=on-failure", "--property=RestartSec=500ms",
            "--property=StartLimitIntervalSec=60s", "--property=StartLimitBurst=4",
            f"--property=BindsTo=steam-display.service {receiver}.service brotato-training.service",
            f"--property=After=steam-display.service {receiver}.service",
            f"--working-directory={folder}", *feed], check=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--connect", action="store_true")
    group.add_argument("--connect-relay", action="store_true")
    group.add_argument("--open", action="store_true")
    group.add_argument("--open-relay", action="store_true", help="Prepare the local-only LiveHime input.")
    group.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.connect:
        connect()
    elif args.connect_relay:
        connect(RELAY_UNIT)
    elif args.open:
        start_preview()
    elif args.open_relay:
        start_preview(relay=True)
    else:
        run_obs()
