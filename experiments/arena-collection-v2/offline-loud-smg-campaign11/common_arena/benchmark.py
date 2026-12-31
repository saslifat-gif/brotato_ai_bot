"""Paired native endpoint checks. Future frames are labels, never state updates."""
import json
from collections import defaultdict
from math import dist, hypot
from statistics import mean
from .audit import overlap, relative, summary
from .records import TEST, TRAIN, closing_windows, elapsed, folder, windows, start_stats, extended_hits
from .motion import xy
from .world import World

THRESHOLDS = dict(player=5, enemies=10, projectiles=5, recall=.95, false_positive_rate=.02)


def evaluate(frame, past, commands, *, legacy=False, stats=None):
    world = World(frame, past=past, legacy=legacy, stats=stats)
    for action,interval in commands:
        world.advance(action, interval)
    return world.state


def measure(past, frames, *, include_cold=False, stats=None):
    first,last = frames[0],frames[-1]
    commands = [(f["applied"], elapsed(f,g)) for f,g in zip(frames,frames[1:])]
    predictions = {"v1":evaluate(first,(),commands,legacy=True),
                   "v2":evaluate(first,past,commands,stats=stats)}
    if include_cold:
        predictions["cold"] = evaluate(first,(),commands,stats=stats)
        # A separate causal check for controllers that refresh every decision.
        predictions["refreshed"] = evaluate(frames[-2],past+frames[:-2],commands[-1:],stats=stats)
    result = defaultdict(list)
    result["duration"].append(elapsed(first,last))
    if include_cold:
        result["refreshed_duration"].append(commands[-1][1])
    for tag,s in predictions.items():
        result["player_"+tag].append(dist(xy(s["player"]),xy(last["player"])))
        result["overlap_"+tag].append((overlap(last),overlap(s)))
    actual,predicted = result["overlap_v2"][0]
    if actual!=predicted:
        positive = last if actual else predictions["v2"]
        negative = predictions["v2"] if actual else last
        ids = {o["runtime_id"] for o in negative["enemies"]+negative["projectiles"]}
        touching = {o["runtime_id"] for o in positive["enemies"]+positive["projectiles"]
                    if not o.get("dead") and o.get("hostile",True) and o.get("size_known")
                    and o["shape"]=="circle" and o["id"]!="res://projectiles/explosion.tscn"
                    and hypot(*relative(positive,o))<=positive["player"]["radius"]+o["radius"]}
        result["missing_at_start" if actual else "missing_at_end"].append(int(not ids & touching))
    for kind in ("enemies","projectiles"):
        def keyed(state):
            return {o["runtime_id"]:o for o in state[kind] if o.get("hostile",True)}
        before = keyed(first)
        tracks = {tag:keyed(s) for tag,s in predictions.items()}
        for rid,o in keyed(last).items():
            actual = relative(last,o)
            if hypot(*actual) > 300:
                continue
            result[kind+"_coverage"].append(int(rid in before))
            if rid not in before:
                continue
            if kind=="projectiles":
                # Diagnostic only. Reused IDs remain in the primary position metric.
                travel = dist(xy(o),xy(before[rid]))
                speed = max(hypot(*xy(t,"velocity")) for t in (before[rid],o))
                result["suspect_projectile"].append(int(travel>speed*(elapsed(first,last)+.05)+40))
                # The game can reuse a projectile ID. Check continuity only for
                # a secondary diagnostic, never to alter primary denominators.
                previous = before[rid]
                continuous = True
                for a,b in zip(frames,frames[1:]):
                    current = next((p for p in b[kind] if p["runtime_id"]==rid),None)
                    if (not current or not current.get("hostile",True)
                            or dist(xy(current),xy(previous)) >
                            max(hypot(*xy(p,"velocity")) for p in (previous,current))*(elapsed(a,b)+.03)+10):
                        continuous = False
                        break
                    previous = current
                result["continuous_projectile"].append(int(continuous))
            for tag,s in predictions.items():
                if rid not in tracks[tag]:
                    if tag!="refreshed":
                        raise AssertionError("A simulated motion trace was deleted")
                    continue
                error = dist(actual,relative(s,tracks[tag][rid]))
                result[kind+"_"+tag].append(error)
                if kind=="projectiles" and continuous:
                    result["continuous_error_"+tag].append(error)
    return result


def score(data,tag):
    values = {k:mean(data[k+"_"+tag]) if data.get(k+"_"+tag) else None
              for k in ("player","enemies","projectiles")}
    overlaps = data.get("overlap_"+tag,[])
    for name,positive in (("recall",True),("false_positive_rate",False)):
        subset = [int(prediction) for actual,prediction in overlaps if actual==positive]
        values[name] = mean(subset) if subset else None
    passed = {k:(x is not None and (x>THRESHOLDS[k] if k=="recall" else x<THRESHOLDS[k]))
              for k,x in values.items()}
    return dict(metrics={k:round(x,5) if x is not None else None for k,x in values.items()},
                excellent=passed)


def bench(matches, horizon=None, source=closing_windows):
    total = defaultdict(list)
    rows = {}
    for m in matches:
        _,meta = folder(m)
        builds = start_stats(m)
        samples = (windows(m,prefix=True) if horizon is None else source(m,horizon))
        row = defaultdict(list)
        for history,frames in samples:
            metrics = measure(history,frames,include_cold=horizon is None,
                              stats=builds.get(frames[0]["wave"]["number"]))
            for k,values in metrics.items():
                row[k].extend(values)
                total[k].extend(values)
        rows[m] = dict(character=meta["character"], windows=len(row.get("duration",[])),
                       metrics=summary(row))
    if not total:
        return {"windows":0,"matches":rows}
    tags = ("v1","v2","cold","refreshed") if horizon is None else ("v1","v2")
    return dict(seconds=[min(total["duration"]),max(total["duration"])],
                scores={tag:score(total,tag) for tag in tags}, aggregate=summary(total), matches=rows)


def report():
    assert not set(TEST) & set(TRAIN)
    late = [m for m in TEST if (folder(m)[0]/"wave-end.jsonl.gz").is_file()]
    data = dict(held_out=TEST, thresholds=THRESHOLDS, short=bench(TEST),
                half_second=bench(late,.5), second=bench(late,1.),
                long_pre_hit=bench(TEST,1.,extended_hits))
    data["meets_all_targets"] = all(
        section.get("scores") and all(section["scores"]["v2"]["excellent"].values())
        for section in (data["short"],data["half_second"],data["second"],data["long_pre_hit"]))
    return data


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="Exit 1 if any v2 accuracy target fails")
    args = p.parse_args()
    data = report()
    print(json.dumps(data,indent=2,allow_nan=False))
    if args.check and not data["meets_all_targets"]:
        raise SystemExit(1)
