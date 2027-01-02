"""Read one change in the viewer panel of the dedicated LiveHime display.

Prefer the detached native 直播互动 panel, even with the main preview
minimized. Public room history can be empty despite active native chat.
This reader cannot post messages, click controls, or change the feed.
"""
import argparse
import base64
import io
import json
import os
import re
import socket
import subprocess as sp
import time
import zlib
from pathlib import Path

from PIL import Image

RUNS = Path(__file__).resolve().parents[2] / "models/live-linux"
WIDTH, HEIGHT = 252, 236  # Exclude the transient scrollbar and the lower join feed.
CAPTURE_FPS = 4
STABLE_FRAMES = 1 + CAPTURE_FPS // 2  # Half a second without scrolling.


def panel_signature(frame, width=WIDTH, height=HEIGHT):
    # The floating arrival toast covers the oldest line. Use only the
    # scrolling message area to detect changes, retaining context in the PNG.
    skip = min(40, max(0, height - 70))
    return f"{zlib.crc32(memoryview(frame)[skip * width * 4:]):08x}"


def location(tree):
    positions = re.findall(
        r'"哔哩哔哩直播姬":\s+\("livehime\.exe" "livehime\.exe"\)\s+'
        r'1644x941\+\d+\+\d+\s+\+(\d+)\+(\d+)', tree)
    if len(positions) != 1:
        raise RuntimeError("LiveHime chat layout unavailable")
    x, y = map(int, positions[0])
    return x + 1369, y + 570


def detached(tree, notices_hidden=False):
    """Locate only the native 320-pixel floating window on the private display."""
    pattern = (r'(0x[0-9a-f]+) \(has no name\): \("livehime\.exe" "livehime\.exe"\)\s+'
               r'320x(\d{3,4})\+0\+0\s+\+(\d+)\+(\d+)\s*$')
    found = []
    for window, h, left, top in re.findall(pattern, tree, re.MULTILINE):
        height, x, y = map(int, (h, left, top))
        if 366 <= height <= 1080 - y and x + 320 <= 1920 and viewable(int(window, 16)):
            # The composer starts 76 pixels above the bottom. Hiding both
            # automatic notice types gives the last 43 pixels back to chat.
            bottom = 79 if notices_hidden else 122
            found.append((x + 8, y + 160, 304, height - 160 - bottom))
    if len(found) > 1:
        raise RuntimeError("Ambiguous floating chat windows")
    return found[0] if found else None


def layout():
    from tools.launch.hime_window import main_window

    tree = sp.check_output(["xwininfo", "-root", "-tree"], text=True, timeout=3)
    try:
        window = main_window(tree)
    except RuntimeError:
        return None
    panel = detached(tree, notices_hidden=(RUNS / "viewer-notices-hidden").is_file())
    if panel:
        return panel
    if not viewable(window):
        return None
    return (*location(tree), WIDTH, HEIGHT)


def bounds():
    rect = layout()
    return rect[:2] if rect else None


def viewable(window):
    try:
        info = sp.check_output(["xwininfo", "-id", hex(window)], text=True, timeout=3,
                               env=dict(os.environ, LC_ALL="C"), stderr=sp.DEVNULL)
    except (sp.CalledProcessError, sp.TimeoutExpired):
        return False
    return "Map State: IsViewable" in info


def public_text(previous, timeout, wave):
    from tools.launch.room_chat import read_change as public_change

    since = int(time.time()) - 120
    result = public_change(since, previous, timeout, wave)
    print(json.dumps(dict(result, panel_source="public_history"), ensure_ascii=False), flush=True)


def bubble_reader():
    """Check the local endpoint without sending a message. A stale file can outlive a reader."""
    path = Path(os.environ["XDG_RUNTIME_DIR"]) / "brotato-decision.sock"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
            probe.connect(str(path))
        return True
    except OSError:
        return False


def match_context(session):
    """Keep public match facts together when the room switches characters."""
    try:
        cfg = json.loads((session / "config.json").read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(cfg, dict) or not cfg.get("new_match"):
        return {}
    context = {}
    character, level = cfg.get("character"), cfg.get("danger")
    if isinstance(character, str) and re.fullmatch(r"character_[a-z_]+", character):
        context["character"] = character
    if type(level) is int and 0 <= level <= 6:
        context["danger"] = level
    previous = cfg.get("continued_from")
    if not isinstance(previous, str) or not re.fullmatch(r"\d{8}-\d{6}-[\w-]+", previous):
        return context
    try:
        summary = json.loads((session.parent / previous / "verified-game.json").read_bytes())
    except (OSError, ValueError):
        return context
    if (isinstance(summary, dict) and summary.get("session") == previous
            and isinstance(summary.get("five_star"), list)
            and type(summary.get("unlocked")) is int
            and 0 <= len(summary["five_star"]) <= summary["unlocked"] <= 50):
        context.update(clears_before=len(summary["five_star"]), unlocked_before=summary["unlocked"])
    return context


def available_mib():
    with open("/proc/meminfo") as memory:
        return next(int(line.split()[1]) // 1024 for line in memory if line.startswith("MemAvailable:"))


def progress():
    session = RUNS / (RUNS / "current").read_text().strip()
    status = session / "match-001" / "status.json"
    manifest = session / "session.json"
    state = json.loads(manifest.read_bytes())["state"]
    try:
        s = json.loads(status.read_bytes())
        updated = status.stat().st_mtime
    except FileNotFoundError:
        # Native chat is already visible during character selection. Never
        # borrow HP, wave number or items from the game that just ended.
        if state == "running":
            state = "starting"
        s = dict(wave=0, hp=None, updates=0)
        updated = manifest.stat().st_mtime
    available = available_mib()
    connected = bubble_reader()
    return dict(session=session.name, state=state, wave=s["wave"], left=round(s.get("wave_left") or 0),
                free_mib=available, bubbles=connected,
                materials=s.get("materials"), hud_stats=s.get("hud_stats", {}),
                hp=s["hp"], max_hp=s.get("max_hp"), updates=s["updates"],
                drops=s.get("hp_drops", 0), rate=s.get("time_scale"),
                stale=time.time() - updated > 35,
                **match_context(session))


def read_change(previous, timeout, wave):
    os.environ.update(DISPLAY=":43", XAUTHORITY=os.environ["XDG_RUNTIME_DIR"] + "/livehime-display/auth")
    position = layout()
    if position is None:
        return public_text(previous, timeout, wave)
    x, y, width, height = position
    # X11 already supplies the raw pixel format and dimensions. Keep the
    # probe and encoder queue short so the first reply can arrive promptly.
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-probesize", "32",
            "-analyzeduration", "0", "-f", "x11grab",
            "-framerate", str(CAPTURE_FPS), "-draw_mouse", "0", "-video_size", f"{width}x{height}",
            "-i", f":43+{x},{y}", "-pix_fmt", "bgr0", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    deadline = time.monotonic() + timeout
    last = None
    stable = frames = 0
    initial = progress()
    with sp.Popen(args, stdout=sp.PIPE) as process:
        try:
            while True:
                frame = process.stdout.read(width * height * 4)
                if len(frame) != width * height * 4:
                    raise RuntimeError("Lost LiveHime panel")
                signature = panel_signature(frame, width, height)
                frames += 1
                stable = stable + 1 if signature == last else 1
                status = progress()
                if signature != previous and stable >= STABLE_FRAMES:
                    if layout() != position:
                        return public_text(previous, 0, wave)
                    png = io.BytesIO()
                    image = Image.frombytes("RGB", (width, height), frame, "raw", "BGRX")
                    if width == 304:
                        image = image.quantize(colors=96, dither=Image.Dither.NONE)
                    image.save(png, "PNG")
                    print(json.dumps(dict(status, panel=signature)), flush=True)
                    print(base64.b64encode(png.getvalue()).decode(), flush=True)
                    return
                if (time.monotonic() >= deadline or status["state"] != "running"
                        or (initial["bubbles"] and not status["bubbles"])
                        or any(status["free_mib"] <= level < initial["free_mib"] for level in (4096, 2048, 1024))
                        or status["stale"] or status["wave"] >= wave) and frames >= STABLE_FRAMES:
                    print(json.dumps(status), flush=True)
                    return
                last = signature
        finally:
            # FFmpeg can have one final frame in flight. Drain it before
            # closing the pipe so a normal match transition doesn't put
            # a broken-pipe error alongside the reader's JSON and PNG.
            process.terminate()
            try:
                process.communicate(timeout=2)
            except sp.TimeoutExpired:
                process.kill()
                process.communicate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", default="")
    parser.add_argument("--seconds", type=int, default=2)
    parser.add_argument("--wave", type=int, default=21)
    args = parser.parse_args()
    read_change(args.previous, min(270, max(2, args.seconds)), args.wave)
