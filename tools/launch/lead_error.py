"""Chronological delay-model evaluation on the turns actually taken.

Use only the preceding acknowledgement, current observation, and elapsed
processing measured before routing. Current acceptance is a label only.
"""
from __future__ import annotations

import argparse
import json
from math import hypot
from pathlib import Path

import numpy as np

from brotato_ai.control.input_delay import InputDelay, processing_forecast
from brotato_ai.domain.actions import ACTION_VECTORS
from tools.launch.control_timing import adjacent, samples


def displacement_error(prediction, old, new, row):
    """Residual for the observed interval, retaining walls and impacts.

    The future observation spacing sets the evaluation horizon only.
    Predict straight movement up to the switch and then along the new
    direction. Delay beyond the endpoint means holding the previous input.
    """
    duration = row["next_frame"] - row["frame"]
    wait = max(0., min(duration, prediction))
    scale = row["speed"] / row["physics_hz"]
    dx = scale*(wait*old[0] + (duration-wait)*new[0]) - row["dx"]
    dy = scale*(wait*old[1] + (duration-wait)*new[1]) - row["dy"]
    return hypot(dx, dy)


def forecasts(rows, *, displacement=False):
    prev = None
    model = InputDelay()
    for row in rows:
        hz = row["physics_hz"]
        if not adjacent(prev, row):
            model.observe(row["published_ms"], row["frame"], hz)
            prev = row
            continue
        # Predict with past measured coasting time only. A long freeze
        # should not make the next half-second of ordinary motion erratic.
        last = min(5., max(0., prev["accepted_frame"] - prev["frame"]))
        shift = row["published_ms"] * hz / 1000. - row["frame"] - model.phase
        estimate = model.observe(row["published_ms"], row["frame"], hz, last)
        interval = row["published_ms"] - prev["published_ms"]
        prior = 26.
        if 51 < interval <= 115:
            prior = min(46., prior + .6 * (interval - 51))
        old, new = ACTION_VECTORS[prev["action"]], ACTION_VECTORS[row["action"]]
        w = hypot(old[0]-new[0], old[1]-new[1])*(row["speed"] or 0.)/hz
        actual = row["accepted_frame"] - row["frame"]
        predictions = dict(fixed=prior*hz/1000, one=1., recent=last,
                           smoothed=model.mean, phase=estimate)
        # A training trace predating the direct measurement can reconstruct
        # the duration from completed stages only. Keep its label distinct.
        elapsed = row.get("pre_route_us")
        measured = elapsed is not None
        if elapsed is None:
            pieces = [row.get(k) for k in ("state_us", "bookkeeping_us", "prediction_us")]
            if all(v is not None for v in pieces):
                elapsed = sum(pieces)
        if (elapsed is not None and row.get("start_ms") is not None
                and all(prev.get(k) is not None for k in ("read_ms", "read_frame", "accepted_ms"))):
            predictions["processing" if measured else "estimated_processing"] = processing_forecast(
                estimate, mean=model.mean, shift=shift, hz=hz, previous_steps=last,
                gap_ms=interval, build_ms=row["published_ms"]-row["start_ms"],
                previous_accept_ms=prev["accepted_ms"]-prev["published_ms"],
                since_read_ms=row["published_ms"]-prev["read_ms"],
                since_read_steps=row["frame"]-prev["read_frame"], pre_route_us=elapsed)
        # A timed pause has two velocity segments. Its position check is
        # separate from the single-switch model in this report.
        if w > 0 and not prev.get("stop_exit") and not row.get("stop_exit"):
            if displacement:
                if (row.get("dx") is None or row.get("dy") is None
                        or row["next_frame"] <= row["frame"]):
                    prev = row
                    continue
                # This extra reference uses the true switch as a diagnostic
                # for unmodelled motion. It is never available for control.
                predictions["actual_switch"] = actual
                errors = {k:displacement_error(y, old, new, row) for k,y in predictions.items()}
            else:
                errors = {k:w*abs(actual-y) for k,y in predictions.items()}
            yield dict(wave=row["wave"], tick=row["tick"], n=actual, errors=errors)
        prev = row


def score(data):
    """Distance error summaries for single-switch intervals."""
    data = list(data)
    result = dict(turns=len(data))
    if not data:
        return result
    for k in dict.fromkeys(key for item in data for key in item["errors"]):
        e = np.array([r["errors"][k] for r in data if k in r["errors"]])
        result[k] = dict(mae=round(e.mean(), 3), rms=round(np.sqrt(np.mean(e*e)), 3),
                         p95=round(float(np.percentile(e, 95)), 3))
        if len(e) != len(data):
            result[k]["turns"] = len(e)
    return result


def paired_sensitivity(data, baseline="phase", candidate="processing"):
    """Compare identical turns and omit each wave once to check leverage.

    Negative differences favor the candidate. The range is descriptive,
    without assuming waves or successive turns are independent samples.
    """
    paired = [r for r in data if {baseline, candidate} <= r["errors"].keys()]
    if not paired:
        return dict(turns=0)
    waves = np.array([r["wave"] for r in paired])
    errors = np.array([[r["errors"][k] for r in paired] for k in (baseline, candidate)])

    def delta(e):
        a, b = e
        return np.array([b.mean()-a.mean(), np.sqrt((b*b).mean())-np.sqrt((a*a).mean()),
                         np.percentile(b, 95)-np.percentile(a, 95)])

    def named(values):
        return dict(zip(("mae", "rms", "p95"), np.round(values, 4).tolist()))

    unique = np.unique(waves)
    result = dict(turns=len(paired), waves=len(unique), change=named(delta(errors)))
    if len(unique) > 1:
        differences = np.stack([delta(errors[:, waves != wave]) for wave in unique])
        result.update(omit_one_min=named(differences.min(0)), omit_one_max=named(differences.max(0)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="+")
    p.add_argument("--displacement", action="store_true",
                   help="compare actual position changes over each observed interval")
    options = p.parse_args()
    for path in options.input:
        rows = list(forecasts(samples(path), displacement=options.displacement))
        print(json.dumps(dict(source=path.parent.parent.name, all=score(rows),
                              measure="displacement" if options.displacement else "switch",
                              paired=paired_sensitivity(rows),
                              first=score(x for x in rows if x["wave"] <= 10),
                              late=score(x for x in rows if x["wave"] > 10))))


if __name__ == "__main__":
    main()
