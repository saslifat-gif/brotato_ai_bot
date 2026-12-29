"""Summarize measurements from completed real matches after the movement cap."""
from collections import Counter, deque
import json
from pathlib import Path

from v4.fresh_progress import history
from v4.live_storage import open_log


def summarize(root):
    m = root / "match-001"
    stat = json.loads((m / "status.json").read_bytes())
    count = changed = worst = 0
    wave = None
    window = deque()
    requested = Counter()
    with open_log(m / "decisions.jsonl", "rt") as data:
        for line in data:
            row = json.loads(line)
            if wave != row["wave_number"]:
                wave = row["wave_number"]
                size = spent = 0
            size += 1
            count += 1
            requested[row["requested_action"]] += 1
            if row["requested_action"] != row["final_action"]:
                spent += 1
                changed += 1
                window.append(count)
            while window and window[0] <= count-100:
                window.popleft()
            worst = max(worst, len(window))
            if spent*100 > 9*size or worst > 9:
                raise ValueError(f"Over budget in {root.name}, decision {count}")
    if (count, changed) != (stat["match_steps"], stat["safety_overrides"]):
        raise ValueError(f"Decision counts differ in {root.name}")
    edge = total = 0
    with (m / "combat.jsonl").open() as data:
        for line in data:
            row = json.loads(line)
            if row["left"] <= 0:
                continue
            total += 1
            x, y = row["x"], row["y"]
            edge += min(x-24, row["width"]-24-x, y-36, row["height"]-12-y) <= 9
    return (stat, count, changed, worst, requested[0], edge, total)


def coverage(status, integrity):
    trained = integrity["trained_steps"]
    partial = integrity["steps"] - trained
    frozen = integrity["inference_only"]
    if trained + partial + frozen != status["match_steps"]:
        raise ValueError("Training records disagree with live step count")
    audit = status.get("reward_audit")
    if audit is None:
        # A partial batch excludes the terminal step regardless of whether
        # the final decision itself was made during a background update.
        return trained, partial, frozen, "excluded" if partial else "unknown", "—", "—"
    if (audit.get("trained_steps"), audit.get("partial_steps"),
            audit.get("inference_steps")) != (trained, partial, frozen):
        raise ValueError("Reward audit disagrees with checkpoint")
    return (trained, partial, frozen, audit["last_decision"],
            f"{audit['trained_universal']:.2f}", f"{audit['trained_character']:.2f}")


def report(runs):
    print("# Live reward and movement record\n")
    print("These rows start at Streamer wave 6 on 28 December. Only verified sessions with "
          "the 9% movement cap appear here. The first row for this change continues the prior shop. "
          "Every other row starts a new match unless the linked record lists a continuation.\n")
    print("U and C are sums of the weighted universal and character rewards over all live steps, "
          "including steps while a frozen copy was acting. They use 0.50 and 0.40 coefficients. "
          "Rewards from different revisions are on different scales. The two coefficients describe "
          "training weights. They do not specify each term's share of earned points.\n")
    print("Changed counts differences between initial requests and final inputs. The peak column "
          "counts changes in a rolling 100 decisions. Every wave prefix also has a 9% limit. "
          "Idle counts requested stops. Edge is the fraction of positive-timer combat samples within "
          "nine units of the estimated player stop on any wall. Sampling is roughly once a second.\n")
    print("| Session | Character | Result | Decisions | Changed | Original | Peak | Idle | Edge | U | C |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    played = edits = 0
    batches = []
    for root, cfg, integrity in history(runs / (runs/"verified").read_text().strip()):
        if not cfg.get("movement_budget") or not (root/"verified-game.json").exists():
            continue
        s, n, k, peak, idle, edge, total = summarize(root)
        batches.append((root.name, *coverage(s, integrity)))
        played += n
        edits += k
        print(f"| [{root.name[9:15]}](./{root.name}/verified-game.json) "
              f"| {cfg['character'].removeprefix('character_').title()} | {s['outcome']} W{s['wave']} "
              f"| {n} | {k} | {1-k/n:.2%} | {peak} | {idle} | {edge/max(1,total):.1%} "
              f"| {s['universal_reward_weighted']:.1f} | {s['character_reward_weighted']:.1f} |")
    if played:
        print(f"\n{edits:,} changes in {played:,} decisions ({edits/played:.2%}). "
              f"The original request was used on {played-edits:,} decisions ({1-edits/played:.2%}).")
        print("\n## Training coverage\n")
        print("Only completed batches contribute to trained U and C. Partial batches and "
              "inference during updates are excluded. Older records lack the reward breakdown. "
              "An unknown final step could belong to a full batch or to inference.\n")
        print("| Session | Trained | Partial | Inference | Final step | Trained U | Trained C |")
        print("|---|---:|---:|---:|---|---:|---:|")
        for name, *fields in batches:
            print(f"| [{name[9:15]}](./{name}/match-001/status.json) | "
                  + " | ".join(map(str, fields)) + " |")


if __name__ == "__main__":
    report(Path(__file__).resolve().parents[2] / "models/live-linux")
