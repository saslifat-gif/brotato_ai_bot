"""Paired dynamics audit. No policy, promotion, native controls or training."""
import json
from collections import defaultdict
from math import hypot
from statistics import mean, median
from .motion import xy
from .records import TEST, TRAIN, CALIBRATE, elapsed, folder, windows
from .world import COMMAND_SECONDS, World


def relative(s, o):
    x,y = xy(s["player"])
    a,b = xy(o)
    return a-x,b-y


def overlap(s):
    """Body and bullet overlap at the endpoint, including unmatched objects."""
    for o in s["enemies"] + s["projectiles"]:
        if (o.get("hostile", True) and o.get("size_known") and not o.get("dead")
                and o["shape"] == "circle" and o["id"] != "res://projectiles/explosion.tscn"
                and hypot(*relative(s,o)) <= o["radius"] + s["player"]["radius"]):
            return True
    return False


def audit_window(frames):
    base = World(frames[0], baseline=True)
    model = World(frames[0], legacy=True)
    for a,b in zip(frames, frames[1:]):
        for world in (base, model):
            world.advance(a["applied"], elapsed(a,b))
    truth = frames[-1]
    tx,ty = xy(truth["player"])
    result = defaultdict(list)
    for name, world in (("instant",base), ("common",model)):
        s = world.state
        x,y = xy(s["player"])
        result["player_"+name].append(hypot(x-tx,y-ty))
        result["overlap_"+name].append((overlap(truth), overlap(s)))
        for kind in ("enemies","projectiles"):
            observed = {o["runtime_id"]:o for o in truth[kind] if o.get("hostile", True)}
            tracks = {o["runtime_id"]:o for o in s[kind] if o.get("hostile", True)}
            for rid,o in observed.items():
                a,b = relative(truth, o)
                if hypot(a,b) > 300:
                    continue
                if name == "instant":
                    result[kind+"_coverage"].append(int(rid in tracks))
                if rid in tracks:
                    u,v = relative(s,tracks[rid])
                    result[kind+"_"+name].append(hypot(a-u,b-v))
    return result


def summary(data):
    out = {}
    for key, values in data.items():
        if key.startswith("overlap_"):
            out[key] = dict(n=len(values), tp=values.count((True, True)),
                            fp=values.count((False, True)), fn=values.count((True, False)),
                            tn=values.count((False, False)))
            continue
        out[key] = dict(n=len(values), mean=round(mean(values),3), median=round(median(values),3))
    return out


def report():
    assert not set(TEST) & set(TRAIN)
    total = defaultdict(list)
    rows = {}
    for m in TEST:
        _, v = folder(m)
        row = defaultdict(list)
        for frames in windows(m):
            for k, values in audit_window(frames).items():
                row[k].extend(values)
                total[k].extend(values)
        rows[m] = dict(character=v["character"], weapon=v["weapon"], danger=v["danger"],
                       windows=len(row.get("player_common", [])), metrics=summary(row))
    return dict(calibration=CALIBRATE, test=TEST, command_seconds=COMMAND_SECONDS,
                metric="endpoint Euclidean error in arena units, coverage is fraction tracked",
                aggregate=summary(total), matches=rows)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
