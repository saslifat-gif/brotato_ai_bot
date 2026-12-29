"""Measure time near walls and requested directions from live match records.

Use measured displacements between snapshots. Position is the start of
each interval, before the new input takes effect. Count simultaneous
outward and inward components separately at corners.
"""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

from brotato_ai.domain.actions import ACTION_VECTORS
from tools.launch.control_timing import adjacent, samples
from v4.live_storage import open_log


def records(path):
    with open_log(path, "rt") as stream:
        for line in stream:
            if line.endswith("\n"):
                yield json.loads(line)


def review(rows, anchors, decisions):
    stats = Counter()
    previous = position = None
    span = corner_span = 0.
    for row in rows:
        key = row["wave"], row["tick"]
        seconds = (row["next_frame"] - row["frame"]) / row["physics_hz"]
        if seconds <= 0:
            raise ValueError(f"Invalid time interval at {key}")
        stats["observed_s"] += seconds
        if not adjacent(previous, row):
            position = None
            span = corner_span = 0.
        previous = row
        if key in anchors:
            a = anchors[key]
            if position is not None:
                error = max(abs(position[0]-a["x"]), abs(position[1]-a["y"]))
                stats["max_error"] = max(stats["max_error"], error)
                stats["checks"] += 1
                # Each endpoint is independently rounded to a tenth.
                if error > .101:
                    raise ValueError(f"Displacement mismatch at {key}: {error}")
            position = a["x"], a["y"]
            width, height = a["width"], a["height"]
        if position is None:
            continue
        x, y = position
        position = x + row["dx"], y + row["dy"]
        stats["tracked_s"] += seconds
        if key in decisions:
            req, final = decisions[key]
            if final != row["action"]:
                raise ValueError(f"Applied action mismatch at {key}")
        else:
            # Live logs flush independently. Preserve duration but omit
            # unmatched inputs from all direction counts.
            req = None
            stats["unmatched"] += 1
        dx, dy = ACTION_VECTORS[req] if req is not None else (0., 0.)
        sides = [(x-24, dx), (width-24-x, -dx), (y-36, dy), (height-12-y, -dy)]
        # Use Bull's corner reward geometry independently of the much
        # narrower nine-unit strip used to count wall contacts.
        if max(min(x-24, width-24-x), min(y-36, height-12-y)) < 150:
            corner_span += seconds
            stats["corner_s"] += seconds
            stats["longest_corner_s"] = max(stats["longest_corner_s"], corner_span)
        else:
            corner_span = 0.
        near = [component for space, component in sides if space <= 9]
        if not near:
            span = 0.
            continue
        span += seconds
        stats["longest_s"] = max(stats["longest_s"], span)
        stats["edge_s"] += seconds
        if req is None:
            continue
        stats["edge_requests"] += 1
        stats["outward"] += min(near) < 0
        stats["inward"] += max(near) > 0
        stats["idle"] += req == 0
    return {k: round(v, 3) for k, v in stats.items()}


def waves(match):
    anchors = {(r["wave"], r["tick"]): r for r in records(match/"combat.jsonl") if r["left"] > 0}
    decisions = {(r["wave_number"], r["tick"]): (r["requested_action"], r["final_action"])
                 for r in records(match/"decisions.jsonl")}
    for wave, rows in groupby(samples(match/"control-timing.jsonl"), key=lambda r: r["wave"]):
        yield wave, review(rows, anchors, decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", nargs="+", type=Path)
    for path in parser.parse_args().matches:
        for wave, values in waves(path):
            print(path.parent.name, wave, json.dumps(values))
