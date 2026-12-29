"""Local intermission source for the current LiveHime session. No desktop capture."""
import argparse
from contextlib import closing
import http.server
import json
import os
import subprocess as sp
import socket
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tools.launch.decision_chat import BOLD, FONT, DecisionChat
from tools.launch.arena_music import ArenaMusic, audio_input
from tools.launch.total_time import clock, previous_time

BASE = Path.home() / ".local/share/brotato-livehime/capture"
RUNS = Path(__file__).resolve().parents[2] / "models/live-linux"


def card(session, dest):
    data = json.loads((session / "match-001/status.json").read_bytes())
    config = json.loads((session / "config.json").read_bytes())
    label = {"victory": "通关成功", "death": "本局结束", "stop": "训练暂停"}.get(
        data["outcome"], "画面恢复中")
    if (level := config.get("danger")) is not None:
        label = ("噩梦" if level == 6 else f"危险 {level}") + "   " + label
    im = Image.new("RGB", (1920, 1080), "#12121a")
    draw = ImageDraw.Draw(im)
    mint, gold, paper = "#79efc6", "#ffce54", "#fff9ef"
    def text(x, y, s, size, color, digits=False):
        font = ImageFont.truetype(BOLD if digits else str(FONT), size)
        draw.text((x,y), s, fill=color, font=font, anchor="mm")
    draw.rounded_rectangle((160,72,1760,842),radius=54,fill="#21202c",outline="#454354",width=4)
    text(960,176,"BROTATO   /   AI",42,mint,True)
    text(960,325,label,106,paper)
    draw.line((295,439,1625,439),fill="#474453",width=3)
    values = (("到达波次",str(int(data["wave"]))),("累计游玩",clock(previous_time(session)+data["elapsed"])),
              (("固定模型决策", str(int(data["match_steps"]))) if data.get("frozen")
               else ("本局训练更新",str(int(data["updates"])))))
    for i,(key,val) in enumerate(values):
        x = 490 + i*470
        text(x,525,key,46,"#cecad8")
        text(x,652,val,76,gold if i==1 else mint,True)
    if config.get("new_match") and data["outcome"] in ("victory", "death"):
        try:
            save, = (session / "match-001/profile/Brotato").glob("*/save_v3_2.json")
            raw = json.loads(save.read_bytes())
            if not raw["data"]["is_unlock_all_save"]:
                count = len(set(raw["characters_unlocked"]))
                wins = raw["data"]["run_won"]
                stars = 0
                for row in raw["difficulties_unlocked"]:
                    for zone in row["zones_difficulty_info"]:
                        best = zone["max_difficulty_beaten"]
                        if (zone["zone_id"] == 0 and best["wave_number"] == 20 and not best["is_coop"]
                                and not best["retries"] and best["difficulty_value"] >= 5
                                and all(best["enemy_"+k] == 1 for k in ("health", "speed", "damage"))):
                            stars += 1
                            break
                text(960,769,f"五星通关 {stars}/50     ·     已解锁 {count} 个角色     ·     各难度累计通关 {wins} 次",34,paper)
        except (ValueError, KeyError, OSError):
            pass
    im.save(dest)


def active(unit):
    # Transient units disappear between matches. Query the loaded units so
    # waiting for the next game does not keep requesting a missing service.
    return bool(sp.check_output(
        ["systemctl", "--user", "list-units", "--no-legend", "--plain",
         "--state=activating,active", unit + ".service"]
    ).strip())


class Server(http.server.HTTPServer):
    allow_reuse_address = True
    timeout = 1


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):
        pass

    def do_GET(self):
        if self.path != self.server.route:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "video/mp2t")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with closing(ArenaMusic()) as music:
            reader, writer = socket.socketpair()
            with reader, writer:
                self.stream(music, reader, writer)

    def stream(self, music, reader, writer):
        cmd = ["ffmpeg","-nostdin","-loglevel","error","-thread_queue_size","3","-probesize","32","-analyzeduration","1","-f","rawvideo","-pix_fmt","bgr0",
               "-s","1920x1080","-framerate","10","-i","pipe:0",
               *audio_input(reader),
               "-c:v","libx264","-threads","2","-preset","ultrafast","-tune","zerolatency",
               "-pix_fmt","yuv420p","-g","10","-c:a","aac","-f","mpegts","pipe:1"]
        with Image.open(self.server.img) as image:
            base = image.tobytes("raw", "BGRX")
        with closing(DecisionChat()) as chat, sp.Popen(cmd,pass_fds=(reader.fileno(),),stdin=sp.PIPE,stdout=self.connection) as process:
            reader.close()
            writer.settimeout(2)
            # This worker can start a full game before the intermission.
            # Load the renderer when the video feed actually connects.
            from tools.launch.arena_card import latest
            try:
                tick = 0
                frame = base
                due = time.monotonic()
                while process.poll() is None:
                    if not tick % 5 and active("brotato-training"):
                        break
                    if not tick % 10:
                        arena = latest(self.server.session)
                        frame = arena or base
                    buf = bytearray(frame)
                    chat.draw(buf)
                    writer.sendall(music.block(arena is not None))
                    process.stdin.write(buf)
                    process.stdin.flush()
                    tick += 1
                    due = max(time.monotonic(), due + .1)
                    time.sleep(max(0., due - time.monotonic()))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            finally:
                writer.close()
                process.stdin.close()
                try:
                    process.wait(timeout=1)
                except sp.TimeoutExpired:
                    process.kill()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    session = args.session
    # The real game owns the endpoint until the match has ended.
    while active("brotato-training"):
        time.sleep(.5)
    if active("brotato-hime-feed"):
        # A stale game reader can remain listening after the game window closes.
        if active("brotato-training") or active("brotato-preview-game"):
            return
        sp.run(["systemctl","--user","stop","brotato-hime-feed"],check=True)
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "result.png"
        card(session,img)
        port = 18497 if active("brotato-obs-relay") else 18496
        with Server(("127.0.0.1",port),Handler) as server:
            server.route = (BASE/"route").read_text().strip()
            server.img = img
            server.session = session
            while not active("brotato-training") and not active("brotato-preview-game"):
                server.handle_request()


if __name__ == "__main__":
    main()
