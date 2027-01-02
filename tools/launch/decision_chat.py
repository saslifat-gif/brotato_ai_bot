"""Short, explicitly sent Codex announcements for the 1080p LiveHime feed."""
import argparse
import os
import socket
import time
import unicodedata
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DURATION = 8.0
REPLY_WAIT = 25.0
REPLY = "【答弹幕】"
MARGIN = 30
WIDTH = 606
HEIGHT = 196
FONT = Path.home() / ".local/share/fonts/brotato-wqy-zenhei.ttc"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# Prefer the stream's configured font. Fresh installs can use a system CJK face.
if os.name == "nt":
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    BOLD = str(fonts / "arialbd.ttf")
    if not FONT.is_file():
        FONT = fonts / "msyh.ttc"
elif not FONT.is_file():
    FONT = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
if not FONT.is_file():
    FONT = Path(BOLD)


def channel():
    return Path(os.environ["XDG_RUNTIME_DIR"]) / "brotato-decision.sock"


def clean(message):
    message = " ".join(message.split())
    if not message or len(message) > 64 or any(
        unicodedata.category(c).startswith("C") for c in message
    ):
        raise ValueError("Use a short public decision, up to 64 visible characters.")
    return message


def layout(message):
    """Wrap complete words when possible and keep Chinese punctuation together."""
    message = clean(message)
    for size in (36, 34, 32, 30, 28, 26):
        font = ImageFont.truetype(str(FONT), size)
        rows = []
        remaining = message
        while remaining and len(rows) < 2:
            n = len(remaining)
            while n and font.getlength(remaining[:n]) > WIDTH - 66:
                n -= 1
            if n < len(remaining):
                # Prefer a sentence boundary if the rest fits on line two.
                split = max(remaining.rfind(ch, 0, n) for ch in "。！？.!?") + 1
                if split and font.getlength(remaining[split:].strip()) <= WIDTH - 66:
                    n = split
                elif remaining[n] in "，。！？、,.!?":
                    n -= 1
                elif remaining[n].isascii() and remaining[n].isalnum():
                    split = remaining.rfind(" ", 0, n + 1)
                    if split > n // 2:
                        n = split
            rows.append(remaining[:n].strip())
            remaining = remaining[n:].strip()
        if not remaining:
            return font, rows
    raise ValueError("Decision does not fit in two lines. Shorten it.")


def heading(message):
    if message.startswith(REPLY):
        return "回复弹幕"
    if message.startswith(("本局训练更新", "本局已更新", "已完成")):
        return "训练进度"
    if message.startswith("直播时长"):
        return "直播计时"
    return "关键决策"


def bubble(message):
    title = heading(message)
    font, rows = layout(message.removeprefix(REPLY))
    image = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(image)
    ink, mint, gold = "#100f15", "#79efc6", "#ffcd56"
    bottom = 172
    draw.rounded_rectangle((4, 7, WIDTH-2, bottom+6), 26, fill=(0, 0, 0, 105))
    draw.polygon([(37, 158), (28, 195), (85, 162)], fill=ink)
    draw.rounded_rectangle((0, 0, WIDTH-5, bottom), 24, fill=ink)
    draw.rounded_rectangle((5, 5, WIDTH-10, bottom-5), 19, fill="#282533", outline="#514c5d", width=2)
    draw.polygon([(44, 157), (36, 184), (76, 157)], fill="#282533")
    # Little terminal mascot and sender label.
    draw.line((45, 20, 45, 30), fill=gold, width=4)
    draw.ellipse((41, 15, 49, 23), fill=gold)
    draw.rounded_rectangle((24, 26, 66, 54), 9, fill=mint)
    draw.rounded_rectangle((29, 31, 61, 49), 6, fill=ink)
    for x in (37, 49):
        draw.rounded_rectangle((x, 35, x+4, 44), 2, fill=mint)
    draw.text((81, 37), "CODEX", fill=mint, font=ImageFont.truetype(BOLD, 28), anchor="lm")
    label_color = {"回复弹幕": "#95dcff", "训练进度": mint}.get(title, gold)
    draw.rounded_rectangle((205, 18, 316, 54), 11, fill=label_color)
    draw.text((260, 35), title, fill=ink, font=ImageFont.truetype(str(FONT), 23),
              stroke_width=1, stroke_fill=ink, anchor="mm")
    for i, line in enumerate(rows):
        y = 108 if len(rows) == 1 else 85 + 46*i
        draw.text((28, y), line, font=font, anchor="lm", fill="#fff9ee",
                  stroke_width=1, stroke_fill="#fff9ee")
    rgba = np.asarray(image, dtype=np.uint16)
    alpha = rgba[:, :, 3:]
    return rgba[:, :, 2::-1] * alpha, 255 - alpha


class DecisionChat:
    """Listen only while a local reader is connected. Never read agent logs."""

    def __init__(self, path=None):
        self.path = path or channel()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.path.unlink(missing_ok=True)
        self.sock.bind(str(self.path))
        self.path.chmod(0o600)
        self.waiting = deque(maxlen=3)
        self.active = None
        self.started = 0

    def close(self):
        self.sock.close()
        self.path.unlink(missing_ok=True)

    def draw(self, buf, now=None):
        now = time.monotonic() if now is None else now
        if self.active and now - self.started >= DURATION:
            self.active = None
        for _ in range(8):
            try:
                data = self.sock.recv(300)
            except BlockingIOError:
                break
            if data == b"\x00":
                self.active = None
                self.waiting.clear()
                continue
            try:
                text = clean(data.decode())
            except ValueError:
                continue
            if text in self.waiting or (self.active and text == self.active[0]):
                continue
            if text.startswith(REPLY):
                # Finish the current bubble and keep consecutive replies in order.
                index = sum(m.startswith(REPLY) for m in self.waiting)
                if len(self.waiting) == self.waiting.maxlen:
                    if index == len(self.waiting):
                        continue
                    self.waiting.pop()
                self.waiting.insert(index, text)
            elif len(self.waiting) < self.waiting.maxlen:
                self.waiting.append(text)
        if not self.active and self.waiting:
            text = self.waiting.popleft()
            try:
                self.active = (text, *bubble(text))
            except (OSError, ValueError):
                return
            self.started = now
        if not self.active:
            return
        _, color, inverse = self.active
        age = now - self.started
        t = min(1., age / .18, (DURATION - age) / .25)
        y = 1080 - MARGIN - HEIGHT + int((1-t)**2 * (HEIGHT+MARGIN))
        if y >= 1080:
            return
        frame = np.frombuffer(buf, np.uint8).reshape(1080,1920,4)
        dest = frame[y:y+HEIGHT, MARGIN:MARGIN+WIDTH, :3]
        h = len(dest)
        dest[:] = (dest * inverse[:h] + color[:h] + 127) // 255
        if h > 41:
            dest[34:40, 355:570] = (88, 79, 76)
            dest[34:40, 355:355+round(215*(1-age/DURATION))] = (198, 239, 121)


def send(message, path=None, *, wait_for_feed=False):
    if wait_for_feed and (message is None or not message.startswith(REPLY)):
        raise ValueError("Only a viewer reply can wait for the next game feed.")
    if message is None:
        data = b"\x00"
    else:
        layout(message)
        data = clean(message).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.settimeout(.3)
        dest = str(path or channel())
        deadline = time.monotonic() + REPLY_WAIT
        while True:
            try:
                sock.sendto(data, dest)
                return
            except (FileNotFoundError, ConnectionRefusedError):
                # The result card temporarily replaces the game reader.
                # Only retry a datagram the kernel definitively rejected.
                left = deadline - time.monotonic()
                if not wait_for_feed or left <= 0:
                    raise
                time.sleep(min(left, .25))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="?")
    parser.add_argument("--clear", action="store_true")
    parser.add_argument("--reply", action="store_true", help="Use the viewer reply label on the game feed")
    parser.add_argument("--wait-for-feed", action="store_true",
                        help="Wait up to 25 seconds for a reply that remains relevant across matches")
    args = parser.parse_args()
    if args.clear == (args.message is not None) or (args.clear and args.reply):
        parser.error("Supply one message or --clear.")
    try:
        if args.wait_for_feed and not args.reply:
            parser.error("--wait-for-feed requires --reply.")
        send(REPLY + args.message if args.reply else args.message, wait_for_feed=args.wait_for_feed)
    except (FileNotFoundError, ConnectionRefusedError):
        parser.error("No connected LiveHime game feed.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Chat cleared." if args.clear else "Decision sent to the local game feed.")
