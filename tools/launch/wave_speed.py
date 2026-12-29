"""Audit the velocity prior against first motion and aligned velocity per wave."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import floor, hypot
from pathlib import Path

import numpy as np

from tools.launch.control_timing import adjacent, samples


def seed(percent):
    if type(percent) is int and -66 <= percent <= 200:
        return floor(450 + 4.5 * percent)
    return None


def measured(row):
    source = row.get("speed_source")
    if source:
        return source == "measured_velocity"
    # Legacy logs did not record provenance. A true speed of 300 would
    # be indistinguishable here. Require a subsequent measured speed.
    return row.get("speed") is not None and abs(row["speed"] - 300.) > .01


def wave(group, percent):
    """Compare estimates on one interval. No extrapolation across a shop."""
    if not group:
        return None
    i = next((j for j, r in enumerate(group) if measured(r)), None)
    if i is None:
        return None
    first, valid = group[0], group[i]
    prior = seed(percent)
    actual = valid["speed"]
    steps = first["next_frame"] - first["accepted_frame"]
    displacement = None
    # Movement begins from rest. This check uses position, independently
    # of the game's velocity. Exclude waits and missing displacement data.
    if (first["action"] and not first.get("stop_exit") and steps > 0
            and first.get("dx") is not None and first.get("dy") is not None):
        displacement = hypot(first["dx"], first["dy"]) * first["physics_hz"] / steps
    return dict(wave=first["wave"], until_velocity_ms=valid["published_ms"]-first["published_ms"],
                opening_samples=i, source=first.get("speed_source") or "legacy",
                first=first["speed"], prior=prior, velocity=actual, displacement=displacement,
                late_unmeasured=sum(not measured(r) for r in group[i+1:]),
                restarts=sum(adjacent(a, b) and not a["action"] and bool(b["action"])
                             for a, b in zip(group[i:], group[i+1:])))


def audit(folder):
    by_wave, speeds = defaultdict(list), {}
    for row in samples(folder / "control-timing.jsonl"):
        by_wave[row["wave"]].append(row)
    with (folder / "combat.jsonl").open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n") and line.strip():
                s = json.loads(line)
                speeds.setdefault(s["wave"], (s.get("stats") or {}).get("speed"))
    return [r for w, group in by_wave.items() if (r := wave(group, speeds.get(w))) is not None]


def errors(rows, ref, estimate):
    err = [abs(s[ref]-s[estimate]) for s in rows if s[ref] is not None and s[estimate] is not None]
    if err:
        return dict(n=len(err), mae=round(float(np.mean(err)), 4), maximum=round(max(err), 4))
    return dict(n=0)


def summary(rows):
    lag = [r["until_velocity_ms"] for r in rows]
    return dict(waves=len(rows), source=Counter(r["source"] for r in rows),
                opening_samples=Counter(r["opening_samples"] for r in rows),
                ms_p50_p95_max=np.percentile(lag, [50, 95, 100]).round(2).tolist() if lag else [],
                restarts=sum(s["restarts"] for s in rows),
                late_unmeasured=sum(s["late_unmeasured"] for s in rows),
                live_vs_velocity=errors(rows, "velocity", "first"),
                prior_vs_velocity=errors(rows, "velocity", "prior"),
                live_vs_position=errors(rows, "displacement", "first"),
                prior_vs_position=errors(rows, "displacement", "prior"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path, nargs="+", help="match-001 folders")
    args = parser.parse_args()
    print(json.dumps(summary([row for path in args.matches for row in audit(path)])))


if __name__ == "__main__":
    main()
