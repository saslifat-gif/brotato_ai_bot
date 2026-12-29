"""User-controlled OBS broadcast. Credentials never travel on command lines."""

import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from urllib.parse import urlsplit

from tools.launch.obs_linux import SINK, prepare

CONFIG = Path.home() / ".config/brotato-ai/bilibili.json"
RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
SESSION = RUNTIME / "brotato-cast"
CAST = "brotato-cast.service"
TRAIN = "brotato-training.service"


def open_center():
    """Open only the account settings page. Leave login to the room owner."""
    desktop = Path.home() / ".local/bin/steam-session"
    system = shutil.which("chromium")
    local = Path.home() / ".local/share/brotato-bili-browser/usr"
    binary = Path(system) if system else local / "lib/chromium/chromium"
    if not binary.is_file():
        raise SystemExit("Install Debian Chromium to open Bilibili Live Center.")
    unit = "brotato-bili-center.service"
    if active(unit):
        print("Live Center is already open on the private Steam display.")
        return
    subprocess.run([str(desktop)], check=True)
    command = [
        "systemd-run",
        "--user",
        "--collect",
        "--unit=" + unit,
        "--property=RuntimeDirectory=brotato-bili-center",
        "--property=RuntimeDirectoryMode=0700",
        "--property=StandardOutput=null",
        "--property=StandardError=null",
        "--setenv=DISPLAY=:41",
        f"--setenv=XAUTHORITY={RUNTIME}/steam-display/Xauthority",
    ]
    if not system:
        command.append(f"--setenv=LD_LIBRARY_PATH={local}/lib/x86_64-linux-gnu")
    subprocess.run(
        [
            *command,
            str(binary),
            "--ozone-platform=x11",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            "--incognito",
            "--disable-notifications",
            "--disable-extensions",
            "--window-size=1440,900",
            f"--user-data-dir={RUNTIME}/brotato-bili-center/profile",
            "https://link.bilibili.com/p/center/index#/my-room/start-live",
        ],
        check=True,
    )
    print(
        "Open your private Steam display and sign in to Bilibili. Check 开播设置 for 第三方开播. This command does not start a stream."
    )


def room_link():
    path = CONFIG.with_name("room-id")
    room = path.read_text().strip() if path.is_file() else ""
    if room.isascii() and room.isdecimal():
        return "https://live.bilibili.com/" + room
    return ""


def validate(server, key):
    if not server or not key or any(ord(c) < 33 or ord(c) == 127 for c in server + key):
        raise SystemExit("Paste each complete value on its own line, without spaces.")
    try:
        url = urlsplit(server)
        host = url.hostname
        _ = url.port
    except ValueError:
        raise SystemExit("Invalid server address.") from None
    if (
        url.scheme not in {"rtmp", "rtmps"}
        or not host
        or url.username is not None
        or url.fragment
        or not host.endswith(
            (
                ".bilivideo.com",
                ".bilibili.com",
                ".bilivideo.cn",
                ".biliapi.net",
                ".acgvideo.com",
            )
        )
    ):
        raise SystemExit("Expected a Bilibili RTMP or RTMPS server. Check 推流地址.")
    if "://" in key:
        raise SystemExit("Expected the separate 推流码 at the second prompt.")
    return {
        "type": "rtmp_custom",
        "settings": {"server": server, "key": key, "use_auth": False},
    }


def configure():
    if not sys.stdin.isatty():
        raise SystemExit("Open an interactive SSH terminal for private entry.")
    print(
        "Paste each value once and press Return. Input is hidden. This won't go live."
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            server = getpass.getpass("推流地址 (server): ").strip()
            key = getpass.getpass("推流码 (stream key): ").strip()
        except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
            raise SystemExit("Cancelled. No changes saved.") from None
    service = validate(server, key)
    CONFIG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=CONFIG.parent, delete=False) as f:
        json.dump(service, f)
    os.replace(f.name, CONFIG)
    print(
        "Saved privately for this Linux account. Offline. Run ~/brotato-ai live when ready."
    )


def service_config():
    if not CONFIG.is_file():
        raise SystemExit("No Bilibili credentials. Run ~/brotato-ai setup first.")
    if CONFIG.stat().st_mode & 0o077:
        raise SystemExit(
            "Bilibili file permissions are too broad. Run ~/brotato-ai setup again."
        )
    try:
        data = json.loads(CONFIG.read_text())["settings"]
        return validate(data["server"], data["key"])
    except (ValueError, TypeError, KeyError):
        raise SystemExit("Invalid settings. Run ~/brotato-ai setup again.") from None


def capture_ready():
    env = dict(
        os.environ, DISPLAY=":41", XAUTHORITY=str(RUNTIME / "steam-display/Xauthority")
    )
    windows = subprocess.check_output(
        ["xwininfo", "-root", "-tree"], env=env, text=True
    )
    target = re.findall(
        r'(0x[0-9a-f]+) "Brotato AI Training": \("Godot_Engine" "Brotato"\)\s+1920x1080\+',
        windows,
    )
    if len(target) != 1:
        raise SystemExit("Expected one 1080p training window. Staying offline.")
    meta = subprocess.check_output(
        ["xprop", "-id", target[0], "_NET_WM_PID"], env=env, text=True
    )
    pid = meta.strip().split()[-1]
    graph = json.loads(subprocess.check_output(["pw-dump"]))
    nodes = {n["id"]: n["info"]["props"] for n in graph if n["type"].endswith(":Node")}
    sinks = [i for i, p in nodes.items() if p.get("node.name") == SINK]
    inputs = [
        nodes[n["info"]["output-node-id"]]
        for n in graph
        if n["type"].endswith(":Link") and n["info"]["input-node-id"] in sinks
    ]
    if (
        len(sinks) != 1
        or len(inputs) != 2
        or not pid.isdigit()
        or any(
            p.get("application.process.binary") != "Brotato.x86_64"
            or str(p.get("application.process.id")) != pid
            for p in inputs
        )
    ):
        raise SystemExit(
            "Game-only stereo audio could not be verified. Staying offline."
        )


def cast_state():
    try:
        lines = (SESSION / "progress").read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return "offline"
    for line in reversed(lines):
        if "==== Streaming Start" in line or (
            "Connection to " in line and " successful" in line
        ):
            return "connected"
        if (
            "==== Streaming Stop" in line
            or "disconnected" in line.lower()
            or "reconnect" in line.lower()
        ):
            return "interrupted"
    return "connecting"


def active(unit):
    return (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit], check=False
        ).returncode
        == 0
    )


def end_cast():
    if active(CAST) or SESSION.exists():
        subprocess.run(["systemctl", "--user", "stop", CAST], check=True)
    print("Local broadcast stopped. Check 结束直播 in Bilibili.")


def confirm():
    service_config()
    if active(CAST) or active("brotato-obs.service"):
        raise SystemExit("Close the existing OBS session first.")
    if (
        not sys.stdin.isatty()
        or input(
            "Start a PUBLIC Bilibili broadcast for one match? Type LIVE to confirm: "
        ).strip()
        != "LIVE"
    ):
        raise SystemExit("Cancelled. No stream started.")


def start_cast(current, previous):
    print("Waiting for the first wave and checking game-only audio…", flush=True)
    for _ in range(100):
        folder = current()
        if (
            folder
            and folder != previous
            and (folder / "match-001/status.json").exists()
        ):
            break
        if not active(TRAIN):
            raise SystemExit(
                "Training stopped. Check ~/brotato-ai logs. No stream started."
            )
        time.sleep(1)
    else:
        raise SystemExit(
            "No combat detected. Training remains private. Check ~/brotato-ai logs."
        )
    capture_ready()
    if (folder.parent / "stop.request").exists() or not active(TRAIN):
        raise SystemExit("Training is stopping. Staying offline.")
    subprocess.run(
        [
            "systemd-run",
            "--user",
            "--collect",
            "--unit=" + CAST,
            "--property=BindsTo=" + TRAIN,
            "--property=After=" + TRAIN,
            "--property=RuntimeDirectory=brotato-cast",
            "--property=RuntimeDirectoryMode=0700",
            "--working-directory=" + str(Path(__file__).resolve().parents[2]),
            "--property=TimeoutStopSec=3",
            "--setenv=DISPLAY=:41",
            f"--setenv=XAUTHORITY={RUNTIME}/steam-display/Xauthority",
            "--setenv=QT_QPA_PLATFORM=xcb",
            "--setenv=DRI_PRIME=pci-0000_01_00_0",
            "--setenv=VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nouveau_icd.json",
            "--setenv=vblank_mode=0",
            "/usr/bin/python3",
            "-m",
            "tools.launch.bilibili",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
    for _ in range(35):
        time.sleep(1)
        if not active(CAST):
            break
        if cast_state() == "connected":
            print(
                f"OBS connected. Check your room {room_link()} on your phone. Stop with ~/brotato-ai end."
            )
            return
    end_cast()
    raise SystemExit(
        "Could not confirm a connection. Check the room, refresh credentials and use ~/brotato-ai end to stop the game."
    )


def publish():
    # systemd removes this per-match profile (including OBS logs) on exit.
    if os.environ.get("RUNTIME_DIRECTORY") != str(SESSION):
        raise SystemExit("Use ~/brotato-ai live.")
    os.umask(0o077)
    prepare(SESSION)
    path = SESSION / "obs-studio/basic/profiles/Brotato/service.json"
    path.write_text(json.dumps(service_config()))
    os.environ["XDG_CONFIG_HOME"] = str(SESSION)
    with (SESSION / "progress").open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execl(
        "/usr/bin/obs",
        "obs",
        "--only-bundled-plugins",
        "--disable-shutdown-check",
        "--startstreaming",
    )


if __name__ == "__main__":
    publish()
