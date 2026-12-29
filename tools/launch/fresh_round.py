"""Verify a completed isolated game and hand off one new match to the local trainer."""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

from tools.launch.total_time import clock
from v4.d5_loadout import LABEL
from v4.fresh_progress import history, progress, verify_game

BASE = Path(__file__).resolve().parents[2]
RUNS = BASE / "models/live-linux"
TRAINER = "brotato-training"


def active(unit):
    return bool(sp.check_output(
        ["systemctl", "--user", "list-units", "--no-legend", "--plain",
         "--state=active,activating,deactivating", unit + ".service"]
    ).strip())


def start(unit, command, *, bound=False):
    args = ["systemd-run", "--user", "--collect", f"--unit={unit}",
            f"--working-directory={BASE}"]
    if bound:
        args.append(f"--property=BindsTo={TRAINER}.service")
    sp.run([*args, *command], check=True)


def report(parent, summary):
    """A local record of the fresh save. Never count archived or installed profiles."""
    levels, wins = progress(parent)
    chain = list(reversed(list(history(parent))))
    elapsed = 0
    attempts = Counter()
    rows = []
    for path, cfg, check in chain:
        status = json.loads((path / "match-001/status.json").read_bytes())
        elapsed += status["elapsed"]
        name = cfg.get("character") or "character_well_rounded"
        level = cfg.get("danger") or 0
        end = status["outcome"]
        if end == "training" and json.loads((path / "session.json").read_bytes())["state"] == "error":
            end = "shop interrupted"
        if end in ("victory", "death") and level == 5:
            attempts[name] += 1
        mode = "Nightmare" if level == 6 else str(level)
        rows.append(f"| [{path.name}](./{path.name}/match-001/status.json) | {LABEL[name]} | {mode} | "
                    f"{end} | {status['wave']} | {clock(status['elapsed'])} | {check['updates']} |")
    when = datetime.fromtimestamp((parent/"session.json").stat().st_mtime).astimezone()
    top = "Nightmare" if summary["highest"] == 6 else f"Danger {summary['highest']}"
    lines = [
        "# Brotato marathon", "",
        f"**{len(summary['five_star'])}/{len(LABEL)} five-star clears** · "
        f"{len(levels)} characters unlocked · {top} available", "",
        f"Through {when:%Y-%m-%d %H:%M:%S %Z} · {summary['victories']} wins in {summary['game']} starts "
        f"· {clock(elapsed)} in matches · {summary['total_updates']:,} training updates", "",
        "Each clear requires a solo wave 20 win with standard enemy settings and zero retries. "
        "Only the original fresh profile counts. A Nightmare win on an already cleared character adds no extra star.", "",
        "## Match history", "",
        "Time includes combat, shops and training during each session. A stopped or interrupted session and its continuation share a game.", "",
        "| Session | Character | Danger | Result | Wave | Time | Updates |",
        "|---|---|---|---|---:|---:|---:|",
        *reversed(rows), "", "## Characters", "",
        "| Character | Best clear | Danger 5 attempts |", "|---|---|---:|",
    ]
    for c in sorted(LABEL, key=LABEL.get):
        best = "Nightmare" if wins.get(c) == 6 else f"Danger {wins[c]}" if c in wins else (
            "Available" if c in levels else "Locked")
        lines.append(f"| {LABEL[c]} | {best} | {attempts[c]} |")
    return "\n".join(lines) + "\n"


def check_result(parent):
    summary = verify_game(parent)
    dest = parent / "verified-game.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(dest)
    if (RUNS / "verified").read_text().strip() == parent.name:
        path = RUNS / "fresh-progress.md"
        tmp = path.with_suffix(".pending")
        tmp.write_text(report(parent, summary))
        tmp.replace(path)
    print(json.dumps(summary), flush=True)
    return summary


def play(parent, character, danger, live_start, *, objective=None, recover=False):
    if (RUNS / "verified").read_text().strip() != parent.name:
        raise RuntimeError("Select the trainer's latest verified checkpoint")
    levels, _ = progress(parent)
    if character not in levels or danger not in range(levels[character] + 1):
        raise ValueError("This character or difficulty is still locked")
    if active(TRAINER) or active("brotato-preview-game") or not active("steam-display"):
        raise RuntimeError("Separate game display is unavailable or busy")
    old = (RUNS / "current").read_text().strip()
    if old != parent.name:
        other = RUNS / old
        # An opening-menu failure hasn't played a wave or earned any progress.
        if ((other / "match-001/status.json").exists()
                or json.loads((other / "session.json").read_bytes())["state"] != "error"
                or json.loads((other / "config.json").read_bytes()).get("continued_from") != parent.name):
            raise RuntimeError("Inspect the newer game before resuming")
    if (RUNS / "stop.request").exists():
        raise RuntimeError("Stop requested")
    cmd = [BASE / "play_linux.sh", "--next-profile", parent, "--audio",
           "--character", character, "--danger", str(danger)]
    if objective:
        cmd += ["--objective", objective]
    if recover:
        cmd = [BASE / "play_linux.sh", "--continue-profile", parent, "--audio"]
    start(TRAINER, cmd)
    deadline = time.monotonic() + 85
    session = None
    linked = False
    if active("brotato-obs-relay"):
        receiver, mode = "brotato-obs-relay", "--connect-relay"
    elif active("brotato-obs-preview"):
        receiver, mode = "brotato-obs-preview", "--connect"
    else:
        receiver, mode = "livehime-wine", None
    live = active(receiver)
    link = ([sys.executable, "-m", "tools.launch.obs_preview", mode]
            if mode else [Path.home() / "livehime", "capture"])
    while time.monotonic() < deadline:
        if not active(TRAINER):
            raise RuntimeError("Opening failed. Check the brotato-training journal.")
        name = (RUNS / "current").read_text().strip()
        if name and name != old:
            if not session:
                session = RUNS / name
                if json.loads((session / "config.json").read_bytes())["continued_from"] != parent.name:
                    raise RuntimeError("Different training session")
                print(f"Session {name}", flush=True)
            if live and not linked and active(receiver) and not active("brotato-results"):
                capture = sp.run(link,
                                 stdout=sp.PIPE, stderr=sp.PIPE, timeout=10)
                if not capture.returncode:
                    linked = True
                    if live_start:
                        start("brotato-total-time",
                              [sys.executable, "-m", "tools.launch.total_time", live_start, session],
                              bound=True)
                    start("brotato-results",
                          [sys.executable, "-m", "tools.launch.result_screen", session])
            status = session / "match-001/status.json"
            if status.is_file() and (not live or linked):
                if live and mode:
                    # The game reader can exit while the native Continue
                    # menu waits for input. Keep the existing result and
                    # clock services. Reattach just the isolated source.
                    from tools.launch.viewer_panel import bubble_reader
                    if not active("brotato-hime-feed"):
                        if active(receiver):
                            sp.run(link, stdout=sp.PIPE, stderr=sp.PIPE, timeout=10)
                        time.sleep(.6)
                        continue
                    if not bubble_reader():
                        time.sleep(.6)
                        continue
                if live:
                    print("Game-only feed and commentary connected", flush=True)
                print(status.read_text(), flush=True)
                return session
        time.sleep(.6)
    raise TimeoutError("Inspect the game and feed before taking further action")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent")
    p.add_argument("--character")
    p.add_argument("--danger", type=int, choices=range(7))
    p.add_argument("--objective")
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--live-start")
    timing.add_argument("--local-preview", action="store_true",
                        help="Show coaching and results without a live broadcast timer.")
    p.add_argument("--recover-shop", action="store_true")
    args = p.parse_args()
    parent = (RUNS / args.parent).resolve(strict=True)
    if parent.parent != RUNS or not parent.is_dir():
        p.error("Expected an isolated profile folder")
    if args.recover_shop:
        from v4.fresh_progress import resumable_shop
        if not (args.live_start or args.local_preview) or args.character or args.objective or args.danger is not None:
            p.error("Shop recovery uses the original character, objective and difficulty")
        character, danger, objective = resumable_shop(parent)
        play(parent, character, danger, args.live_start, objective=objective, recover=True)
        return
    check_result(parent)
    if args.character:
        if args.danger is None or not (args.live_start or args.local_preview):
            p.error("Provide the Danger level and either the broadcast start or --local-preview")
        play(parent, args.character, args.danger, args.live_start, objective=args.objective)


if __name__ == "__main__":
    main()
