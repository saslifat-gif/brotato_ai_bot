"""Measure a delayed sampled controller without comparing unrelated clocks.

Time precedes movement in the game callback, so read_ms is not the instant
the position becomes visible. The independently observed physical displacement
starts on the first physics step *after* accepted_frame. The first possible
new command affects accepted_frame + 1 whether or not it changes direction.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def samples(path):
    for line in Path(path).open():
        # The current match may still be appending its most recent block.
        if not line.endswith("\n"):
            break
        batch = json.loads(line)
        for row in batch["rows"]:
            yield dict(zip(batch["columns"], row, strict=True))


def adjacent(prev, row):
    """Never count a shop, skipped acknowledgement, or reconnect as physics lag."""
    return (prev is not None and prev["wave"] == row["wave"]
            and prev["sequence"] + 1 == row["sequence"]
            and prev["next_frame"] == row["frame"] and prev["next_ms"] == row["published_ms"]
            and prev["physics_hz"] == row["physics_hz"])


def measures(rows):
    """Frame delays use simulation time. CPU and bridge durations use wall time.

    For uniform event times *on the physics grid*, include each frame
    between used observations exactly once. An event appearing on frame k
    can first enter the controller at s_i, where s_(i-1) < k <= s_i.
    The old input is held through A_i, so residual steps are A_i-k.
    """
    prev = None
    for r in rows:
        s, a, n = r["frame"], r["accepted_frame"], r["next_frame"]
        dt = 1000 / r["physics_hz"]
        old = a - s
        if not 0 <= old < n - s:
            prev = None
            continue
        current = dict(
            wave=r["wave"], enemies=r["enemies"], tick=r["tick"],
            build_ms=r["published_ms"] - r["start_ms"],
            publication_to_accept_ms=r["accepted_ms"] - r["published_ms"],
            accept_to_read_ms=r["read_ms"] - r["accepted_ms"],
            publication_to_read_ms=r["read_ms"] - r["published_ms"],
            snapshot_to_read_ms=r["read_ms"] - r["start_ms"],
            publication_gap_ms=r["next_ms"] - r["published_ms"],
            inference_ms=r["prediction_us"] / 1000, selector_ms=r["decision_us"] / 1000,
            send_overhead_ms=(r["decision_to_wire_us"] - r["decision_us"]) / 1000,
            read_frame_offset=r["read_frame"] - a,
            old_steps=old, old_ms=old*dt, first_position_ms=(old+1)*dt,
            sample_steps=n-s, new_steps=n-a,
            first_position_by_next_sample=n-a >= 1,
            two_steps_by_next_sample=n-a >= 2,
            two_steps_before_next_sample=n-a > 2,
        )
        for name in ("early", "in_physics"):
            if r.get(name) is not None:
                current[name] = r[name]
        for name in ("state", "bookkeeping"):
            if r.get(name+"_us") is not None:
                current[name+"_ms"] = r[name+"_us"]/1000
        for name in ("projectile_ms", "phase_ms", "combat_ms", "enemies_ms", "predict_during_update"):
            if r.get(name) is not None:
                current[name] = r[name]
        if r.get("prediction_cpu_us") is not None:
            current["inference_cpu_ms"] = r["prediction_cpu_us"]/1000
            current["inference_off_cpu_ms"] = max(0, r["prediction_us"]-r["prediction_cpu_us"])/1000
        if r.get("prediction_gc") is not None:
            current["collection_during_inference"] = r["prediction_gc"] >= 0
        if r.get("forecast_s") is not None:
            current["forecast_ms"] = 1000 * r["forecast_s"]
            current["forecast_error_ms"] = abs(current["forecast_ms"] - old*dt)
        if r.get("in_range") is not None and r.get("ready") is not None:
            current["has_target"] = bool(r["in_range"])
            current["ready_in_range"] = bool(r["ready"])
            if r["ready"]:
                current["stopped_when_ready"] = r["action"] == 0
                current["pickup_when_ready"] = bool(r["action"] and r.get("source") == "material_pickup")
        if adjacent(prev, r):
            held = a - prev["accepted_frame"]
            speed = r["speed"]
            moving = bool(prev["action"])
            age = range(old, old + s - prev["frame"])
            current.update(held_steps=held, held_ms=held*dt,
                           changed=r["action"] != prev["action"],
                           event_old_steps=list(age), event_old_ms=[j*dt for j in age])
            if speed is not None:
                current.update(coast_distance=old*dt*speed*moving/1000,
                               held_distance=held*dt*speed*moving/1000)
                if prev.get("stop_exit") or r.get("stop_exit"):
                    from brotato_ai.domain.actions import ACTION_VECTORS
                    if prev.get("stop_exit"):
                        wait = max(0, prev["accepted_frame"]+2-s)
                        current["coast_distance"] = max(0, old-wait)*speed/r["physics_hz"]
                        current["held_distance"] = max(0, held-2)*speed/r["physics_hz"]
                        current["stop_duration_steps"] = min(2, held)
                        current["planned_exit_steps"] = max(0, held-2)
                    if r.get("dx") is not None and r.get("dy") is not None:
                        def displacement(packet, first, last):
                            key = packet.get("stop_exit") or packet["action"]
                            start = packet["accepted_frame"] + (2 if packet.get("stop_exit") else 0)
                            steps = max(0, last-max(first, start))
                            return np.multiply(ACTION_VECTORS[key], steps*speed/r["physics_hz"])
                        predicted = displacement(prev, s, a) + displacement(r, a, n)
                        current["stop_position_error"] = float(np.linalg.norm(predicted-[r["dx"], r["dy"]]))
                elif current["changed"] and r.get("dx") is not None and r.get("dy") is not None:
                    from brotato_ai.control.reachability import infer_steps
                    from brotato_ai.domain.actions import ACTION_VECTORS
                    # A stopped or wall-clipped trajectory may have no unique
                    # fit. Keep that count separate from actual discrepancies.
                    fit = infer_steps((r["dx"], r["dy"]),
                                      np.multiply(ACTION_VECTORS[prev["action"]], speed),
                                      np.multiply(ACTION_VECTORS[r["action"]], speed),
                                      n-s, hz=r["physics_hz"], tolerance=.15)
                    current["turn_matched"] = fit is not None
                    if fit is not None:
                        current["turn_error_steps"] = fit - old
        prev = r
        yield current


def summary(rows):
    result = {"n": len(rows)}
    if not rows:
        return result
    for field in dict.fromkeys(k for r in rows for k in r):
        if field in ("tick", "wave"):
            continue
        values = [r[field] for r in rows if r.get(field) is not None]
        if not values:
            continue
        if isinstance(values[0], list):
            values = [v for group in values for v in group]
        if not values:
            continue
        if isinstance(values[0], bool):
            result[field] = round(sum(values) / len(values), 5)
            continue
        quantiles = np.percentile(values, (50, 90, 95, 99), method="inverted_cdf")
        stats = dict(n=len(values), mean=round(float(np.mean(values)), 4),
                     maximum=max(values))
        stats.update(zip(("p50", "p90", "p95", "p99"), [round(float(q), 4) for q in quantiles]))
        if field.endswith("steps") or field == "read_frame_offset":
            stats["histogram"] = dict(sorted(Counter(values).items()))
        result[field] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--wave", type=int)
    parser.add_argument("--min-enemies", type=int)
    parser.add_argument("--max-enemies", type=int)
    parser.add_argument("--turns", action="store_true")
    opts = parser.parse_args()
    records = []
    for r in measures(samples(opts.input)):
        if opts.wave is not None and r["wave"] != opts.wave:
            continue
        if opts.min_enemies is not None and (r["enemies"] is None or r["enemies"] < opts.min_enemies):
            continue
        if opts.max_enemies is not None and (r["enemies"] is None or r["enemies"] > opts.max_enemies):
            continue
        if opts.turns and not r.get("changed"):
            continue
        records.append(r)
    print(json.dumps(summary(records), indent=2))


if __name__ == "__main__":
    main()
