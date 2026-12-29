"""Bounded training adjustments. No change to player input or the safety controller."""
import json
import math
import time
from pathlib import Path

RISKS = ("enemy", "projectile", "telegraph", "boundary")
LABELS = dict(zip(RISKS, ("敌人接触", "弹幕", "预警区", "地图边缘")))
KEYS = dict(zip(RISKS, ("enemy", "projectile", "indicator", "boundary")))


def fit(rows, previous=None):
    """Online mean of avoidable risk per move, with exponential forgetting."""
    estimates = {k: (previous or {}).get(k, 0.0) for k in RISKS}
    for row in rows:
        for k in RISKS:
            reduced = row["requested_risk"][k] - row["applied_risk"][k]
            target = min(1., max(0., reduced)) if row["override"] else 0.
            estimates[k] += (target - estimates[k]) / 256
    return estimates


def recommendation(scores, drop, kl):
    hazard = max(scores, key=scores.get)
    focus = hazard if scores[hazard] >= .035 else "base"
    # Reduce step size for a large policy change or a sudden HP loss.
    cautious = kl >= .015 or drop >= .20
    return focus, cautious


def settings(folder, steps):
    """Reject stale, future, or malformed commands. Only fixed presets are accepted."""
    try:
        record = json.loads((Path(folder) / "coach.json").read_bytes())
        if not 0 <= time.time() - record["time"] <= 35:
            return "base", False
        if not 0 <= steps - record["steps"] <= 768:
            return "base", False
        if record["focus"] in (*RISKS, "base") and type(record["cautious"]) is bool:
            return record["focus"], record["cautious"]
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return "base", False


def tune(learner, folder, steps):
    focus, cautious = settings(folder, steps)
    rate = 7.5e-5 if cautious else 1e-4
    learner.model.learning_rate = rate
    learner.model.lr_schedule = lambda _: rate
    return focus, rate


def penalty(focus, info):
    if focus not in KEYS or not info.get("safety_overridden"):
        return 0.
    key = KEYS[focus]
    diff = info.get(f"hazard_{key}_risk", 0.) - info.get(f"hazard_applied_{key}_risk", 0.)
    if not math.isfinite(diff) or info.get("hazard_risk_reduction", 0.) <= 0:
        return 0.
    return .01 * min(1., max(0., diff))
