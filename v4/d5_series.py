"""Play a finite list of new, separate solo games in one local evaluation instance.

Start the first run with play_danger5.ps1. This driver only takes over after
the previous game has a verifiable terminal result. It never calls Restart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from brotato_ai.bridge.client import BridgeClient
from brotato_ai.bridge.protocol import ui_action_message
from brotato_ai.ui.roster import PROFILES
from v4.d5_loadout import LABEL, RANGER, check_display, starting_choice
from v4.verify_danger5 import export, verify


ROOT = Path(__file__).resolve().parents[1]
PLAYERS = (RANGER, *PROFILES)
ORDER = [c.removeprefix("character_") for c in PLAYERS]
LOSS_CONFIRM = "/root/Main/UI/RetryWave/Menu/OkButton"


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_name(path.name+".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    for i in range(15):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 14:
                raise
            time.sleep(.06)


def return_action(state):
    """Only allow unambiguous end-of-run navigation, never retry or quit."""
    scene = state.get("scene")
    phase = state.get("phase")
    if phase not in ("game_over", "victory", "menu") or not scene:
        return None
    if phase == "menu" and scene not in ("EndRun", "GameOver", "Victory", "RunResults"):
        return None
    controls = state.get("ui", {}).get("opening", [])
    if scene == "Main":
        if phase == "game_over" and state.get("dead") and len(controls) == 1:
            c = controls[0]
            if (c.get("path") == LOSS_CONFIRM and c.get("button") and c.get("enabled")
                    and c.get("text") == "OK_BUTTON"):
                return LOSS_CONFIRM
        return None
    allowed = ("ExitButton", "MainMenuButton", "BackToMenuButton", "ReturnToMenuButton",
               "BackToMainMenuButton", "TitleScreenButton", "MenuButton",
               "ConfirmButton", "OKButton", "OkButton")
    matches = []
    for c in controls:
        path = c.get("path", "")
        name = path.rsplit("/", 1)[-1]
        if name == "ExitButton" and not (
                path == "/root/EndRun/MarginContainer/VBoxContainer/HBoxContainer3/ExitButton"
                and c.get("text") == "MENU_RETURN_MAIN"):
            continue
        if (c.get("button") and c.get("enabled") and name in allowed
                and path.startswith("/root/"+scene+"/")
                and not any(t in path.lower() for t in ("retry", "restart", "..", "quit", "options", "pause"))):
            matches.append((allowed.index(name), path))
    if not matches:
        return None
    matches.sort()
    return matches[0][1] if len(matches) == 1 or matches[0][0] != matches[1][0] else None


def title(previous, timeout=32, require_borderless=True):
    prior = load(previous/"terminal.json")
    if prior.get("phase") not in {"victory", "game_over"}:
        raise ValueError("Previous match is not over")
    client = BridgeClient()
    client.start()
    end = time.monotonic()+timeout
    next_click = time.monotonic()+1.5
    seen = set()
    last = None
    try:
        while time.monotonic() < end:
            state = client.wait_for_state(timeout_sec=10, after_tick=last)
            if prior.get("session") != state.get("session") or not state.get("session"):
                raise ValueError("Different game instance")
            last = state["tick"]
            if require_borderless and not check_display(client.last_hello or {}):
                raise ValueError("Borderless mode unavailable: "+str((client.last_hello or {}).get("display")))
            if state["phase"] == "combat":
                raise ValueError("Another game is already in progress")
            controls = state.get("ui", {}).get("opening", [])
            if state["scene"] == "TitleScreen" and starting_choice(controls, 0):
                return
            if controls:
                key = (state["scene"], tuple(c.get("path") for c in controls))
                if key not in seen:
                    seen.add(key)
                    write(previous/"result_controls.json", dict(phase=state["phase"],
                          scene=state["scene"], controls=controls))
                    print("Result screen", state["scene"], state["phase"], len(controls), flush=True)
            if time.monotonic() < next_click:
                continue
            target = return_action(state)
            if target == LOSS_CONFIRM and prior.get("phase") != "game_over":
                raise ValueError("Defeat dialog after a different outcome")
            if target and target not in seen:
                print("Result button", target, flush=True)
                client.send(ui_action_message(target, int(last)), timeout_sec=3)
                seen.add(target)
                next_click = time.monotonic()+1.5
        raise TimeoutError("No verified way to return to the title screen")
    finally:
        client.close()


def confirmed(directory):
    result = verify(directory)
    settings = load(directory/"settings.json")
    for name, expected in settings["code"].items():
        source = directory/"source"/Path(name).name
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source snapshot for {directory.name}: {name}")
    recorded = directory/"verified.json"
    if not recorded.is_file():
        export(directory, result)
    if result != load(recorded) or result["danger"] != 5 or result["retries"]:
        raise ValueError(f"Inconsistent result for {directory.name}")
    if not result["bridge_retry_disabled"] or settings["restart"]:
        raise ValueError(f"Expected a fresh game with wave retries disabled: {directory.name}")
    return result


def refresh_report(lab, report, current=None):
    """Keep gameplay independent of a viewer holding a report file open."""
    if report:
        from v4.d5_scoreboard import publish
        try:
            publish(lab, report, current=current)
        except OSError as exc:
            print("Report pending", exc, flush=True)


def wait_for_launcher(previous, names, report):
    """Follow a live first game without taking its bridge connection."""
    lab = previous.parent
    settings = load(previous/"settings.json")
    if not settings.get("require_borderless") or not check_display(load(previous/"opening.json")["bridge"]):
        raise ValueError("The live game must already be running in borderless mode")
    write(lab/"series.json", dict(name=previous.name, previous=None, remaining=names,
                                 seed=settings["seed"], phase="playing"))
    print("Following", previous.name, "then", len(names), "more games", flush=True)
    while not (previous/"verified.json").is_file():
        if (previous/"error.json").exists():
            raise RuntimeError("First controller reported an error")
        if time.time() - (previous/"status.json").stat().st_mtime > 90:
            raise TimeoutError("First controller stopped reporting progress")
        refresh_report(lab, report, current=previous.name)
        time.sleep(5 if (previous/"terminal.json").exists() else 15)


def run(profile, previous, names, seed, report=None, wait=False):
    lab = previous.parent
    if len(set(names)) != len(names):
        raise ValueError("Duplicate character in series")
    settings, = profile.glob("765*/settings.json")
    if load(settings)["settings"]["fullscreen"]:
        raise ValueError("Expected the isolated borderless profile")
    if wait and not (previous/"verified.json").exists():
        wait_for_launcher(previous, names, report)
    summary = confirmed(previous)
    names_in_game = load(previous/"options.json")["CharacterSelection"]["options"]
    if not all("character_"+name in names_in_game for name in names):
        raise ValueError("A character is unavailable on this save")
    old = {load(p.with_name("settings.json"))["character"] for p in lab.glob("*/verified.json")}
    if any("character_"+name in old for name in names):
        raise ValueError("Already evaluated a requested character")
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT/"src"), str(ROOT))),
                       PYTHONUTF8="1")
    refresh_report(lab, report)
    for index, name in enumerate(names):
        if (lab/"stop-after-match").exists():
            break
        character = "character_"+name
        destination = lab/name
        if destination.exists():
            raise FileExistsError(destination)
        print("Previous result", summary["character"], summary["phase"], summary["wave"], flush=True)
        # Leave time to see the results before returning to the title.
        pause = 6 - (time.time()-(previous/"finish.json").stat().st_mtime)
        if pause > 0:
            time.sleep(pause)
        title(previous)
        entry = dict(name=name, previous=previous.name, remaining=names[index+1:],
                     seed=seed+index, phase="playing")
        write(lab/"series.json", entry)
        print("Playing", LABEL[character], "Danger 5", flush=True)
        args = [sys.executable, "-u", "-m", "v4.danger5", "--profile", str(profile),
                "--output", str(destination), "--auto-start", "--character", character,
                "--seed", str(seed+index), "--require-borderless"]
        with destination.with_suffix(".log").open("x", encoding="utf8") as out, \
                destination.with_suffix(".err").open("x", encoding="utf8") as err:
            process = subprocess.Popen(args, cwd=ROOT, env=environment, stdout=out, stderr=err)
            while True:
                try:
                    code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    try:
                        refresh_report(lab, report, current=name)
                    except (ValueError, KeyError) as exc:
                        print("Report pending", exc, flush=True)
            if code:
                raise RuntimeError(f"Controller interrupted for {name}. See {name}.err")
        summary = confirmed(destination)
        if summary["character"] != LABEL[character]:
            raise RuntimeError("Character did not match request")
        write(lab/"series.json", dict(entry, phase=summary["phase"], wave=summary["wave"]))
        refresh_report(lab, report)
        previous = destination
    print("Last result", summary["character"], summary["phase"], summary["wave"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--wait-for-result", action="store_true",
                        help="Allow an active borderless first game to finish before taking over")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("characters", nargs="+", choices=ORDER)
    args = parser.parse_args()
    run(args.profile.resolve(), args.previous.resolve(), args.characters, args.seed, args.report, args.wait_for_result)
