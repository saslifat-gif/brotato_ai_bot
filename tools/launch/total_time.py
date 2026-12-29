"""Send elapsed broadcast and combined gameplay times through the live game feed."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from tools.launch.decision_chat import send

INTERVAL = 300


def clock(seconds):
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def previous_time(session):
    total = 0
    seen = {session}
    while parent := json.loads((session / "config.json").read_bytes()).get("continued_from"):
        if Path(parent).name != parent:
            raise ValueError("Invalid training folder")
        session = session.parent / parent
        if session in seen:
            raise ValueError("Circular training history")
        seen.add(session)
        total += json.loads((session / "match-001/status.json").read_bytes())["elapsed"]
    return total


def reminder(live, game):
    return f"直播时长 {clock(live)}。累计游玩 {clock(game)}"


def arena_summary(session):
    """Show the completed evaluation once when the frozen model enters play."""
    try:
        cfg = json.loads((session/'config.json').read_bytes())
        if not cfg.get('inference_only') or cfg['arena_trial']['mode']!='arena_only':
            return None
        parent = cfg['continued_from']
        if not parent or Path(parent).name != parent or parent.startswith('.'):
            return None
        d = json.loads((session.parent/parent/'arena-progress.json').read_bytes())
        if d['phase']=='ready':
            if d.get('linked_stage')=='ready':
                return (f"前8波模拟平均静止收益{d['linked_income']:.1f}材料，"
                        f"后期10秒存活率{d['late_checked']:.2%}。移动和商店模型已锁定。")
            return (f"已完成{int(d['episodes']):,}局模拟。"
                    f"10秒存活率{d['survival']:.2%}，本局模型固定。")
    except (OSError,KeyError,TypeError,ValueError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("start", help="Bilibili live_time in Hong Kong time")
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    start = datetime.fromisoformat(args.start).replace(tzinfo=ZoneInfo("Asia/Hong_Kong")).timestamp()
    prior = previous_time(args.session)
    summary = arena_summary(args.session)
    next_mark = 0
    while True:
        elapsed = max(0, int(time.time() - start))
        if elapsed >= next_mark:
            try:
                state = json.loads((args.session / "match-001/status.json").read_bytes())
                if state["outcome"] != "training":
                    return
                if summary and state.get("frozen"):
                    send(summary)
                    summary = None
                message = reminder(elapsed, prior + state["elapsed"])
                send(message)
                print(message, flush=True)
                next_mark = (elapsed // INTERVAL + 1) * INTERVAL
            except (OSError, ValueError, KeyError):
                time.sleep(1)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
