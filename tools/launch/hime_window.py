"""Minimize or restore only the dedicated LiveHime main window on display 43."""

import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess as sp
import time


def memory_status():
    """Read the live publisher's actual cgroup without opening its preview."""
    try:
        group = sp.check_output(["systemctl", "--user", "show", "--property=ControlGroup",
                                 "--value", "livehime-wine.service"],
                                text=True, stderr=sp.DEVNULL, timeout=3).strip()
        if not group.startswith("/") or Path(group).name != "livehime-wine.service":
            return None
        return memory_line(Path("/sys/fs/cgroup") / group.lstrip("/"))
    except (OSError, ValueError, sp.SubprocessError):
        # A stopped or restarting client should not break training status.
        return None


def memory_line(group):
    def limit(key):
        value = (group / key).read_text().strip()
        return None if value == "max" else int(value)
    gib = 1024**3
    used = int((group/"memory.current").read_text())
    high = limit("memory.high")
    maximum = limit("memory.max")
    swap = int((group/"memory.swap.current").read_text())
    events = dict(row.split() for row in (group/"memory.events").read_text().splitlines() if row.strip())
    summary = [f"LiveHime RAM {used/gib:.2f} GiB"]
    if high is not None:
        margin = (high-used)/gib
        summary.append(f"{abs(margin):.2f} GiB {'below' if margin >= 0 else 'above'} {high/gib:g} GiB soft limit")
    if maximum is not None:
        summary.append(f"{maximum/gib:g} GiB ceiling")
    summary.append(f"swap {swap/1024**2:.0f} MiB")
    summary.append(f"high events {events.get('high', 'unknown')}, OOM kills {events.get('oom_kill', 'unknown')}")
    return " | ".join(summary)


def main_window(tree):
    windows = re.findall(r'(0x[0-9a-f]+) "哔哩哔哩直播姬": \("livehime\.exe" "livehime\.exe"\)'
                         r'\s+1644x941[+-]', tree)
    if len(windows) != 1:
        raise RuntimeError("Expected one dedicated LiveHime main window.")
    return int(windows[0], 16)


def display_env():
    auth = Path(os.environ["XDG_RUNTIME_DIR"]) / "livehime-display/auth"
    if not auth.is_file():
        raise RuntimeError("The dedicated display is closed.")
    return dict(os.environ, DISPLAY=":43", XAUTHORITY=str(auth))


def change_window(minimize):
    sp.run(["systemctl", "--user", "is-active", "--quiet", "livehime-wine"], check=True)
    env = display_env()
    tree = sp.check_output(["xwininfo", "-root", "-tree"], env=env, text=True, timeout=3)
    win = main_window(tree)
    if minimize and re.search(r'livehime\.exe.*502x468', tree):
        raise RuntimeError("Leave the verification dialog available to the room owner.")

    def hidden():
        state = sp.check_output(["xprop", "-id", hex(win), "_NET_WM_STATE"],
                                env=env, text=True, timeout=3)
        return "_NET_WM_STATE_HIDDEN" in state

    if hidden() == minimize:
        return
    os.environ["DISPLAY"] = env["DISPLAY"]
    os.environ["XAUTHORITY"] = env["XAUTHORITY"]
    x = ctypes.CDLL("libX11.so.6")
    x.XOpenDisplay.restype = ctypes.c_void_p
    d = ctypes.c_void_p(x.XOpenDisplay(b":43"))
    if not d:
        raise RuntimeError("No private display connection.")
    try:
        if minimize:
            x.XIconifyWindow(d, ctypes.c_ulong(win), 0)
        else:
            x.XMapRaised(d, ctypes.c_ulong(win))
        x.XSync(d, 0)
    finally:
        x.XCloseDisplay(d)
    for _ in range(20):
        time.sleep(.1)
        if hidden() == minimize:
            return
    raise RuntimeError("The window manager did not confirm the requested state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["minimize", "show"])
    action = parser.parse_args().action
    change_window(action == "minimize")
    print("LiveHime is minimized." if action == "minimize" else "LiveHime is open on display 43.")
