"""Run reward swaps only. Use training logs for summaries without evaluation games."""
import argparse
import json
import os
from pathlib import Path
from statistics import fmean
import time

from tools.launch.streamer_arena import (DEFAULT_LINKS, LINK_METRICS, LINK_SWAPS, OBJECTIVE,
                                        ESCAPE_METRICS, ESCAPE_SWAPS,
                                        PROFILES, WORKERS, fit_profiles, full_checkpoint)
from tools.launch.streamer_shop import BASE, games
from v4.practice.runtime import atomic_json


def means(rows):
    if not rows:
        return {}
    keys = ("common_score", "kills", "wallet", "survival", "damage_ratio", *LINK_METRICS)
    return {key: fmean(r[key] for r in rows) for key in (*keys,*ESCAPE_METRICS) if key in rows[0]}


def summarize(out):
    """Measure change only at a constant horizon. All observations came from fitting."""
    candidates = json.loads((out/"candidates.json").read_bytes())
    throughput = json.loads((out/"throughput.json").read_bytes())
    profiles, start, end = [], [], []
    for index, candidate in enumerate(candidates[1:]):
        branch = out/f"fit-{index:02d}"
        with (branch/"progress.jsonl").open() as stream:
            rows = list(map(json.loads, stream))
        five = [r for r in rows if r["horizon"] == 5]
        ten = [r for r in rows if r["horizon"] == 10]
        # The first and fourth quarters of the five-second training block.
        # Mixing these with ten-second rollouts would inflate totals.
        n = len(five)//4
        early, late = means(five[:n]), means(five[-n:])
        if index < len(PROFILES):
            start.extend(five[:n])
            end.extend(five[-n:])
        profiles.append(dict(index=index, reward=candidate["reward_parameters"],
                             escape_weight=candidate.get("escape_weight"),
                             links=candidate["link_weights"], waves=candidate["training_waves"],
                             starts=rows[-1]["starts"], first_5s=early, last_5s=late,
                             final_10s=means(ten)))
    # Use the final training block for selection. The elite specialist
    # sees a different distribution and keeps its own checkpoint.
    best = max(profiles[:len(PROFILES)], key=lambda r:r["final_10s"]["common_score"])
    checkpoint = full_checkpoint(candidates[1+best["index"]], out)
    summary = dict(mode="training_only", objective=throughput["objective"], throughput=throughput,
                   first_5s=means(start), last_5s=means(end), profiles=profiles,
                   chosen_by="mean common score on ten-second training rollouts",
                   selected_profile=best["index"], checkpoint=checkpoint)
    atomic_json(out/"training-summary.json", summary)
    # Keep the direct fit independent of the marathon's verified deployment.
    atomic_json(out/"training-choice.json", checkpoint)
    return summary


def train(out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    names = games()
    started = time.monotonic()
    state = dict(phase="prepare", mode="direct_fit", objective=OBJECTIVE, workers=WORKERS,
                 episodes=0, progress=0.)
    def write():
        state["elapsed"] = time.monotonic()-started
        atomic_json(out/"progress.json", state)
    write()
    atomic_json(out/"games.json", names)
    atomic_json(out/"run.json", dict(mode="direct_fit", objective=OBJECTIVE, train=names[:-1],
                                    profiles=PROFILES, link_swaps=LINK_SWAPS, escape_swaps=ESCAPE_SWAPS, reference=DEFAULT_LINKS,
                                    base=json.loads((BASE/"best.json").read_bytes())))
    _, choices = fit_profiles(out, names, state, write, started, starts=1_600_000,
                              generations=80, late_fit=(400_000, 80))
    state.update(phase="fit_complete", progress=1., candidates=len(choices)-1)
    write()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--summarize-only", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    if not args.summarize_only:
        from v4.live_storage import require_arena_space
        require_arena_space(args.out)
        train(args.out)
    d = summarize(args.out)
    print("Training starts", d["throughput"]["starts"], "selected", d["selected_profile"])
    print("Common score", d["first_5s"]["common_score"], d["last_5s"]["common_score"])


if __name__ == "__main__":
    main()
