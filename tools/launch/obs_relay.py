"""Relay a native OBS program to LiveHime entirely on loopback. No login or recording."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import queue
import select
import subprocess as sp
import sys
import threading
import time

from tools.launch.obs_preview import CAPTURE, RELAY_UNIT, prepare_preview

LOCAL = "127.0.0.1"
PUBLISH = "rtmp://127.0.0.1:18498/obs"


def source():
    # Import the same validated game capture used by the original scene.
    sys.path.insert(0, str(CAPTURE))
    import feed
    with HTTPServer((LOCAL, 18497), feed.Feed) as server:
        server.serve_forever()


def prepare_local(base, route):
    prepare_preview(base, route, relay=True)
    ini = base / "obs-studio/global.ini"
    ini.write_text(ini.read_text().replace("WarnBeforeStartingStream=true", "WarnBeforeStartingStream=false"))
    profile = base / "obs-studio/basic/profiles/Brotato"
    (profile / "service.json").write_text(json.dumps({
        "type": "rtmp_custom", "settings": {"server": PUBLISH, "key": "program", "use_auth": False},
    }))
    # The local hop is never uploaded. Preserve detail for the final encoder.
    settings = profile / "basic.ini"
    settings.write_text(settings.read_text().replace("VBitrate=6000", "VBitrate=18000")
                        .replace("Preset=veryfast", "Preset=ultrafast")
                        .replace("keyint=120", "keyint=60 bframes=0 threads=5"))


class Client(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != self.server.route:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "video/mp2t")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.settimeout(2)
        packets = queue.Queue(96)
        self.server.packets = packets
        print("Local program reader connected", flush=True)
        try:
            while self.server.packets is packets:
                self.wfile.write(packets.get(timeout=5))
        except (OSError, queue.Empty):
            pass
        finally:
            self.server.packets = None
            print("Local program reader disconnected", flush=True)


def verify_sender(pid):
    info = sp.check_output(["ss", "-Htnp", "state", "established", "dport", "=", ":18498"],
                           text=True, timeout=2)
    if info.count("127.0.0.1:18498") != 1 or f"pid={pid}," not in info:
        raise RuntimeError("Expected only this OBS instance on the local relay.")


def forward(program, encoder, server):
    checked = False
    total = 0
    last = time.monotonic()
    while program.poll() is None and encoder.poll() is None:
        if not select.select([encoder.stdout], [], [], 1)[0]:
            if time.monotonic() - last > 180:
                raise RuntimeError("No local OBS output.")
            continue
        chunk = os.read(encoder.stdout.fileno(), 65536)
        if not chunk:
            break
        if not checked:
            verify_sender(program.pid)
            checked = True
            print("Native OBS verified on loopback", flush=True)
        total += len(chunk)
        packets = server.packets
        if packets is not None:
            try:
                packets.put_nowait(chunk)
            except queue.Full:
                server.packets = None
        elapsed = time.monotonic() - last
        if elapsed >= 30:
            print(f"OBS program {total*8/elapsed/1e6:.1f} Mbps, reader={server.packets is not None}", flush=True)
            last, total = time.monotonic(), 0
    raise RuntimeError("Native OBS relay closed.")


def relay():
    runtime = Path(os.environ["XDG_RUNTIME_DIR"]) / RELAY_UNIT
    if os.getenv("RUNTIME_DIRECTORY") != str(runtime) or os.getenv("DISPLAY") != ":43":
        raise SystemExit("Use the dedicated loopback relay.")
    base = runtime / "private"
    route = (CAPTURE / "route").read_text().strip()
    prepare_local(base, route)
    os.environ["XDG_CONFIG_HOME"] = str(base)
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-listen", "1",
               "-i", PUBLISH + "/program", "-map", "0:v:0", "-map", "0:a:0",
               "-c", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "mpegts",
               "-muxdelay", "0", "-flush_packets", "1", "pipe:1"]
    with HTTPServer((LOCAL, 18496), Client) as server, (runtime / "local.log").open("w") as log:
        server.route, server.packets = route, None
        server.timeout = 1
        threading.Thread(target=server.serve_forever, daemon=True).start()
        encoder = sp.Popen(command, stdout=sp.PIPE, stderr=log, bufsize=0)
        program = None
        try:
            for _ in range(40):
                address = sp.check_output(["ss", "-Hltnp", "sport", "=", ":18498"], text=True)
                if "127.0.0.1:18498" in address and f"pid={encoder.pid}," in address:
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("No private OBS receiver.")
            program = sp.Popen(["/usr/bin/obs", "--startstreaming", "--only-bundled-plugins",
                                "--disable-shutdown-check", "--disable-missing-files-check"],
                               stdout=log, stderr=log)
            forward(program, encoder, server)
        finally:
            for p in (program, encoder):
                if p and p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=2)
                    except sp.TimeoutExpired:
                        p.kill()
                        p.wait()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", action="store_true")
    group.add_argument("--local", action="store_true")
    if parser.parse_args().source:
        source()
    else:
        relay()
