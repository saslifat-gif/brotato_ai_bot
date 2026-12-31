"""Run with Python 3.11. Inputs stay untouched. Distances are in game units."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "arena-audit"


def load(folder, name):
    path = ROOT / folder / (name + ".jsonl")
    with (gzip.open(str(path) + ".gz") if name in ("hits", "samples")
          else path.open("rb")) as stream:
        return list(map(json.loads, stream))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def closest(frame, horizon):
    """Sweep relative circular motion. Active slash rectangles only at t=0."""
    player = frame["player"]
    for group in ("enemies", "projectiles", "attack_indicators"):
        for obj in frame[group]:
            if group == "projectiles" and not obj["hostile"]:
                continue
            x, y = (obj["position"][k] - player["position"][k] for k in "xy")
            if group == "attack_indicators":
                if not obj["active"] or obj["shape"] != "rectangle":
                    continue
                c, s = math.cos(obj["rotation"]), math.sin(obj["rotation"])
                dist = math.hypot(max(0, abs(x*c+y*s)-obj["width"]/2),
                                  max(0, abs(y*c-x*s)-obj["height"]/2))
                t = 0
            elif obj["size_known"] and obj["shape"] == "circle":
                u, v = (obj["velocity"][k] - player["velocity"][k] for k in "xy")
                t = min(horizon, max(0, -(x*u+y*v)/max(1e-9, u*u+v*v)))
                dist = math.hypot(x+t*u, y+t*v) - obj["radius"]
            else:
                continue
            yield dist-player["radius"], obj["id"].split("/")[-1], t, obj["runtime_id"]


def event_row(label, hit):
    frames = hit["frames"]
    last = frames[-1]
    row = dict(run=label, wave=last["wave"]["number"], tick=last["tick"],
               hp=last["player"]["health"], lost=hit["lost"], frames=len(frames),
               span_ms=last["published_at_ms"]-frames[0]["published_at_ms"],
               skipped_ticks=last["tick"]-frames[0]["tick"]+1-len(frames),
               source=last["source"], requested=last["requested"], applied=last["applied"],
               changes=sum(t["requested"] != t["applied"] for t in frames))
    for ms in (0, 42, 83):
        gap, name, time, rid = min(closest(last, ms/1000))
        row.update({f"nearest_{ms}": name, f"id_{ms}": rid,
                    f"gap_{ms}": round(gap, 2), f"closest_ms_{ms}": round(time*1000, 1)})
    return row


def forecasts(label, hits):
    # Compare on identical observed triples, never across two hit buffers.
    errors = {}
    seen = set()
    for hit in hits:
        frames = hit["frames"]
        for a,b,c in zip(frames, frames[1:], frames[2:]):
            ids = tuple(t["tick"] for t in (a,b,c))
            if ids in seen:
                continue
            seen.add(ids)
            dt = (c["published_at_ms"]-b["published_at_ms"])/1000
            prev = (b["published_at_ms"]-a["published_at_ms"])/1000
            if min(dt,prev) <= 0:
                continue
            for group in ("projectiles","enemies"):
                x,y,z = ({o["runtime_id"]:o for o in t[group]
                          if o["size_known"] and o.get("hostile", True)} for t in (a,b,c))
                for rid in x.keys() & y.keys() & z.keys():
                    name = y[rid]["id"].split("/")[-1] if group=="projectiles" else group
                    raw, tracked = [], []
                    for k in "xy":
                        p,q,r = (m[rid]["position"][k] for m in (x,y,z))
                        raw.append(q + dt*y[rid]["velocity"][k] - r)
                        tracked.append(q + dt*(q-p)/prev - r)
                    errors.setdefault(name, []).append((math.hypot(*raw), math.hypot(*tracked)))
    for name, pairs in errors.items():
        raw, tracked = zip(*pairs)
        yield dict(run=label, group=name, predictions=len(pairs),
                   velocity_median_error=round(median(raw),3),
                   tracked_median_error=round(median(tracked),3),
                   tracked_better=sum(b<a for a,b in pairs))


def main():
    OUT.mkdir(exist_ok=True)
    events, waves, comparisons, motion = [], [], [], []
    for label, folder in (("Demon", "Nightmare-Demon"), ("Streamer", "Nightmare-Dots")):
        hits, samples, logs, shop = (load(folder, n) for n in ("hits","samples","waves","shop"))
        print(label, sum(w["steps"] for w in logs), len(samples), len(hits), len(shop))
        events.extend(event_row(label, hit) for hit in hits)
        motion.extend(forecasts(label, hits))
        for w in logs:
            n = w["wave"]
            records = [t for t in samples if t["wave"]["number"] == n]
            losses = [h["lost"] for h in hits if h["frames"][-1]["wave"]["number"] == n]
            assert len(losses) == w["hits"] and sum(losses) == w["damage"]
            waves.append(dict(run=label, wave=n, steps=w["steps"], samples=len(records),
                hz=round(w["steps"]/w["combat_seconds"], 2), overrides=w["overrides"],
                sampled_changes=sum(t["requested"] != t["applied"] for t in records),
                weapons=" ".join(o["id"] for o in records[-1]["combat"]["weapons"]),
                hits=w["hits"], damage=w["damage"], kills=w["kills"], outcome=w["outcome"]))
    for policy in ("original", "combined"):
        with (ROOT / f"arena-{policy}.csv").open() as stream:
            data = list(csv.DictReader(stream))
        for w in logs:  # Streamer only, slingshot benchmarks
            rows = [r for r in data if int(r["wave"]) == w["wave"]]
            assert len(rows) == len({r["seed"] for r in rows})
            row = dict(policy=policy, wave=w["wave"], reached=len(rows),
                       cleared=sum(int(r["clear"]) for r in rows),
                       unclassified=sum(int(r["damage"]) > 0 and
                           not any(int(r[k]) for k in ("warning","bullet","body")) for r in rows))
            for k in ("hits","damage","kills","max_hp"):
                values = [int(r["hp_max" if k == "max_hp" else k]) for r in rows]
                row.update({f"live_{k}": w[k], f"median_{k}": median(values),
                            f"max_{k}": max(values), f"at_least_live_{k}": sum(v>=w[k] for v in values)})
            comparisons.append(row)
    write("events.csv", events)
    write("motion.csv", motion)
    write("waves.csv", waves)
    write("benchmarks.csv", comparisons)


if __name__ == "__main__":
    main()
