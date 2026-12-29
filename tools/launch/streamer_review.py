"""Estimate stationary income on an observed route, with pickup ambiguity.

Match increases near a whole second of uninterrupted zero displacement.
An increase can also contain pickups. Treat one credit at most per second,
never infer credits over missing observations, and report tolerance sensitivity.
An optional different starting balance holds movement, purchases within the
wave and other wallet changes fixed. It ignores speed, damage and kill effects.
"""
from __future__ import annotations

import argparse
from itertools import groupby
from pathlib import Path

from brotato_ai.domain.streamer import credit
from tools.launch.control_timing import adjacent, samples
from tools.launch.stack_review import records


def opening_seconds(row, opening):
    """Adjust only the first income clock, when the spawn precedes logging."""
    if not opening or opening["wave"] != row["wave"]:
        return 0.
    lag = (row["frame"] - opening["physics_frame"]) / row["physics_hz"]
    t = opening["wave_length"] - opening["wave_left"] + lag
    return t if 0 <= t <= .25 else 0.


def replay(rows, extra=0, *, tolerance=0.10, boundary=True, opening=None):
    """Use only matched intervals from one wave. Frames are physics steps."""
    if not 0 <= tolerance < .5:
        raise ValueError("Tolerance must be less than half a second")
    prev = None
    span = longest = still = duration = 0.
    start = end = None
    matched = earned = change = gaps = last = 0
    for r in rows:
        if prev and r["wave"] != prev["wave"]:
            raise ValueError("Review each wave separately")
        a, b = r.get("wallet"), r.get("next_wallet")
        if a is None or b is None or r.get("dx") is None or r.get("dy") is None:
            raise ValueError("This session lacks paired positions or wallet readings")
        if start is None:
            start = a
            initial = opening_seconds(r, opening)
        if prev and (not adjacent(prev, r) or a != end):
            gaps += 1
            span = last = 0
            initial = 0.
        end = b
        dt = (r["next_frame"] - r["frame"]) / r["physics_hz"]
        if dt <= 0:
            raise ValueError("Frame order")
        duration += dt
        stationary = r["dx"] == r["dy"] == 0
        if stationary:
            span += dt
            longest = max(longest, span)
            still += dt
        # The last old-input step can complete a second just before
        # movement. Keep ambiguous boundaries optional for comparison.
        clock = span + initial
        sec = round(clock)
        if (sec > last and abs(clock - sec) <= tolerance + 1.e-8
                and (stationary or boundary) and b - a >= credit(a)):
            matched += 1
            earned += credit(a)
            change += credit(a + extra + change) - credit(a)
            last = sec
        if not stationary:
            span = last = 0
            initial = 0.
        prev = r
    if start is None or start + extra < 0:
        raise ValueError("Need a wave and a feasible starting balance")
    return dict(start=start, end=end, seconds=round(duration, 2), gaps=gaps,
                still_pct=round(100 * still / duration, 1), longest_s=round(longest, 2),
                matches=matched, estimate=earned, marginal=change)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("match", type=Path)
    cli.add_argument("--extra", type=int, default=0, help="Extra materials at each selected wave start")
    cli.add_argument("--wave", type=int, action="append")
    args = cli.parse_args()
    openings = {x["wave"]: x for x in records(args.match, "waves")}
    for w, rs in groupby(samples(args.match / "control-timing.jsonl"), key=lambda r: r["wave"]):
        if args.wave and w not in args.wave:
            continue
        rows = list(rs)
        baseline = replay(rows, args.extra, opening=openings.get(w))
        strict = replay(rows, args.extra, tolerance=.05, boundary=False, opening=openings.get(w))
        print(w, baseline, "stricter estimate", strict["estimate"], "marginal", strict["marginal"])


if __name__ == "__main__":
    main()
