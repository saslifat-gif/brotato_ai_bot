"""Build isolated V4 movement targets and logged shop examples without updating weights."""
import argparse
import gzip
import json
import random
from pathlib import Path
import numpy as np
from v4.combat_base import FullArenaCombatVectorizer
from .records import training_folder, starts, elapsed
from .audit import overlap
from .motion import xy
from .world import World, HORIZON


def menus(match):
    path, _ = training_folder(match)
    with (path / "shop.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            i = row["selected_index"]
            actions = row["actions"]
            if not 0 <= i < len(actions) or actions[i]["id"] != row["selected_id"]:
                raise ValueError("Shop action does not match recorded index")
            # No pressed buttons, hindsight receipts, policy scores or source in features.
            obs = {key: row[key] for key in ("wave", "phase", "build", "counters")}
            obs["actions"] = [{key:a[key] for key in ("role","enabled","choice") if key in a}
                              for a in actions]
            yield {"observation": obs, "selected_index": i}


def rollout(state, action, cadence):
    """Hold one command through a short drill. All alternatives share identical timing."""
    world = World(state)
    gap, touches = 1e6, 0
    profiles = {}
    for interval in cadence:
        event = world.advance(action, interval)
        gap = min(gap, event["gap"])
        touches += event["materials_touched"]
        profiles[round(world.elapsed,8)] = min(300.,max(-300.,gap)),touches
        if world.done:
            break
    return profiles


def target(state, action, cadence):
    return next(reversed(rollout(state,action,cadence).values()))


def schedule(rng):
    """Share a 24 Hz timing trace and land on each quarter-second boundary."""
    trace = []
    for _ in range(4):
        ticks = 6
        while ticks:
            step = min(ticks, rng.choice((1,2)))
            trace.append(step/24)
            ticks -= step
    return trace


def recorded_labels(records):
    """Separate native command sequences and endpoint targets from policy input."""
    row,offset,actions,durations,positions,contacts = [],[0],[],[],[],[]
    for index,frames in records:
        row.append(index)
        for f,g in zip(frames,frames[1:]):
            actions.append(f["applied"])
            durations.append(elapsed(f,g))
            positions.append(xy(g["player"]))
            contacts.append(overlap(g))
        offset.append(len(actions))
    return dict(row=np.asarray(row,"i"),offset=np.asarray(offset,"i"),
                command=np.asarray(actions,"i"),elapsed=np.asarray(durations,"f"),
                player_xy=np.asarray(positions,"f").reshape(-1,2),
                overlap=np.asarray(contacts,bool))


def export(seed, count, matches, wave, dest, revision):
    if not 1 <= count <= 128 or not matches:
        raise ValueError("Use 1–128 samples per training recording")
    for m in matches:
        training_folder(m)
    dest.mkdir(parents=True, exist_ok=False)
    encoder = FullArenaCombatVectorizer()
    manifest = dict(seed=seed, revision=revision, wave=wave, horizon_seconds=HORIZON,
                    version=2, recordings={})
    for m in matches:
        rng = random.Random(f"{seed}/{m}")
        _, meta = training_folder(m)
        records = []
        states = starts(m, rng.getrandbits(64), count, wave, contextual=True,recorded=records)
        native = recorded_labels(records)
        records.clear()
        features, intervals = [], []
        profiles = {k:[] for k in (.25,.5,1.)}
        for state in states:
            features.append(encoder.build(state.state))
            cadence = schedule(rng)
            intervals.append(cadence+[0.]*(24-len(cadence)))
            targets = [rollout(state, a, cadence) for a in range(9)]
            for horizon in profiles:
                profiles[horizon].append([t[horizon] for t in targets])
        x = np.stack(features)
        if not np.isfinite(x).all() or np.abs(x).max() > 1:
            raise ValueError("Out-of-range V4 features")
        labels = {}
        for h,values in profiles.items():
            suffix = "" if h==1 else f"_{int(h*1000)}ms"
            labels["clearance"+suffix] = np.asarray(values,dtype="f")[:,:,0]
            labels["material_touches"+suffix] = np.asarray(values,dtype="i")[:,:,1]
        np.savez_compressed(dest / f"{m:03}.npz", observation=x, **labels,
                            has_history=np.asarray([bool(s.past) for s in states]),
                            interval_seconds=np.asarray(intervals, dtype="f"))
        np.savez_compressed(dest / f"{m:03}-native.npz", **native)
        n = 0
        with gzip.open(dest / f"{m:03}-shop.jsonl.gz","wt",encoding="utf8") as out:
            for row in menus(m):
                if wave is None or row["observation"]["wave"]["number"] == wave:
                    print(json.dumps(row, separators=(",",":")), file=out)
                    n += 1
        manifest["recordings"][m] = dict(character=meta["character"], weapon=meta["weapon"],
                                           danger=meta["danger"], states=len(x), menus=n,
                                           with_history=sum(bool(s.past) for s in states),
                                           recorded_steps=len(native["command"]))
        print(m, meta["character"], len(x), "states,", n, "menus", flush=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--matches", type=int, nargs="+", required=True)
    parser.add_argument("--wave", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    export(args.seed,args.count,args.matches,args.wave,args.out,args.revision)


if __name__ == "__main__":
    main()
