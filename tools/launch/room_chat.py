"""Read recent public viewer messages for review when LiveHime is minimized."""

import argparse
from datetime import datetime
import json
import time
import unicodedata
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
import zlib

from tools.launch.viewer_panel import progress


def recent(rows, since, previous, current):
    """Return just the text of fresh messages, excluding account metadata."""
    results = []
    last = previous
    for row in rows:
        try:
            dt = datetime.strptime(row["timeline"], "%Y-%m-%d %H:%M:%S")
            stamp = int(dt.replace(tzinfo=ZoneInfo("Asia/Hong_Kong")).timestamp())
        except (KeyError, TypeError, ValueError):
            continue
        if not max(since, current - 180) <= stamp <= current + 5:
            continue
        raw = row.get("text")
        if not isinstance(raw, str):
            continue
        message = " ".join("".join(c for c in raw if not unicodedata.category(c).startswith("C")).split())
        if not message:
            continue
        ref = f"{stamp}-{zlib.crc32(message.encode()):08x}"
        if ref == previous:
            results.clear()
        else:
            results.append(message[:180])
        last = ref
    return results, last


def messages():
    from tools.launch.bilibili import room_link
    link = room_link()
    if not link:
        raise SystemExit("Missing viewer room number.")
    url = "https://api.live.bilibili.com/xlive/web-room/v1/dM/gethistory?roomid=" + link.rsplit("/", 1)[-1]
    with urlopen(Request(url, headers={"Referer": link, "User-Agent": "Mozilla/5.0"}), timeout=6) as resp:
        payload = json.loads(resp.read(262144))
    if payload.get("code") != 0:
        raise ValueError("Public chat unavailable")
    return payload["data"]["room"]


def read_change(since, previous, timeout, wave):
    end = time.monotonic() + min(270, max(0, timeout))
    next_read = 0
    while True:
        state = progress()
        if time.monotonic() >= next_read:
            try:
                items, ref = recent(messages(), since, previous, int(time.time()))
            except (ValueError, KeyError, OSError, TypeError):
                return dict(state, chat_unavailable=True)
            if items:
                return dict(state, viewer_text=items, last=ref)
            next_read = time.monotonic() + 10
        if (time.monotonic() >= end or state["state"] != "running" or state["wave"] >= wave
                or not state["bubbles"] or state["stale"] or state["free_mib"] < 4096):
            return state
        time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since", type=int, required=True, help="Earliest message time, in Unix seconds.")
    p.add_argument("--previous", default="")
    p.add_argument("--seconds", type=int, default=0)
    p.add_argument("--wave", type=int, default=21)
    args = p.parse_args()
    print(json.dumps(read_change(args.since, args.previous, args.seconds, args.wave), ensure_ascii=False))
