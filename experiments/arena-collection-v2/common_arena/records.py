"""Explicit recording split. Training only sees snapshots, never recorded actions."""
import gzip
import json
from dataclasses import dataclass
from itertools import groupby
from random import Random
from . import ROOT

TRAIN = (1, 2, 3, 4, 7, 9, 10, 11, 12, 15, 16, 17, 18, 19, 21, 23, 24)
TEST = (5, 6, 8, 13, 20, 25, 26)
CALIBRATE = (2, 9, 17, 23)
FIELDS = ("arena", "wave", "player", "combat", "counters", "enemies",
          "projectiles", "attack_indicators", "pickups")


def folder(match):
    path = ROOT / "trial-marathon" / f"match-{match:03}"
    if not all((path / name).is_file() for name in ("verified.json", "terminal.json", "finish.json")):
        raise ValueError(f"{match} is not closed")
    v = json.loads((path / "verified.json").read_bytes())
    if (v.get("partial_trial") or v.get("retries") != 0 or not v.get("character")
            or v.get("phase") not in ("victory", "game_over") or v["native_waves"] != v["wave"]):
        raise ValueError(f"{match} is not a complete recording")
    return path, v


def training_folder(match):
    if match in TEST:
        raise ValueError(f"Recording {match} is reserved for evaluation")
    path, v = folder(match)
    for name in ("shop.jsonl", "samples.jsonl.gz", "hits.jsonl.gz"):
        if not (path / name).is_file():
            raise ValueError(f"Recording {match} lacks {name}")
    return path, v


def read(match, name):
    path, _ = folder(match)
    with gzip.open(path / (name + ".jsonl.gz")) as stream:
        for line in stream:
            yield json.loads(line)


def snapshot(frame):
    return dict(phase="combat", **{k: frame[k] for k in FIELDS})


@dataclass
class Scenario:
    """The prefix is private simulator context, never part of the observation."""
    state: dict
    past: tuple
    stats: dict


def start_stats(match):
    """A shop receipt for wave N can initialize wave N+1, never wave N."""
    path,_ = folder(match)
    builds = path/"builds.json"
    if not builds.is_file():
        return {}
    return {int(k)+1:entry.get("stats",{}) for k,entry in json.loads(builds.read_bytes()).items()
            if k.isdigit() and entry.get("wave")==int(k)}


def scenario(past, frame, stats=None):
    # Keep earlier applied inputs for motion timing. Never keep the reset action.
    before = tuple({k:h[k] for k in ("wave","player","combat","enemies","projectiles","applied")}
                   for h in past)
    return Scenario(snapshot(frame), before, (stats or {}).get(frame["wave"]["number"],{}))


def closing_windows(match, horizon=1.):
    """Disjoint command sequences ending on real native observations within 20 ms."""
    if not 0 < horizon <= 1:
        raise ValueError("Horizon outside (0, 1]")
    for _, group in groupby(read(match,"wave-end"), key=lambda f:f["wave"]["number"]):
        rows = list(group)
        start = 5
        while start < len(rows)-1:
            end = start
            while end+1 < len(rows) and elapsed(rows[start],rows[end+1]) <= horizon:
                end += 1
            frames = rows[start:end+1]
            if (elapsed(rows[start],rows[end]) >= horizon-.020 and
                    all(.015 < elapsed(a,b) <= .16 for a,b in zip(frames,frames[1:]))):
                yield rows[max(0,start-16):start], frames
                start = end+1
            else:
                start += 1


def extended_hits(match, horizon=1.):
    """Longer pre-hit sequences require overlapping frame buffers, not interpolated input."""
    tail = []
    selected = set()
    for hit in read(match,"hits"):
        fs = hit["frames"]
        if not fs:
            continue
        wave = fs[-1]["wave"]["number"]
        fs = [f for f in fs if f["wave"]["number"]==wave]
        # Stitch only on an actual shared command and timestamp.
        shared = next((i for i,f in enumerate(tail)
                       if f["tick"]==fs[0]["tick"] and f["wave"]["number"]==wave
                       and f["published_at_ms"]==fs[0]["published_at_ms"]
                       and f["applied"]==fs[0]["applied"]),None)
        tail = ((tail[:shared] if shared is not None else [])+fs)[-48:]
        start = next((i for i,f in enumerate(tail) if elapsed(f,tail[-1])<=horizon),len(tail)-1)
        frames = tail[start:]
        if elapsed(frames[0],frames[-1]) < horizon-.02:
            continue
        keys = {(wave,f["tick"]) for f in frames}
        if (keys & selected or
                any(not .015 < elapsed(a,b) <= .16 for a,b in zip(frames,frames[1:]))):
            continue
        selected.update(keys)
        yield tail[max(0,start-16):start],frames


def elapsed(a, b):
    return a["wave"]["time_left"] - b["wave"]["time_left"]


def windows(match, limit=48, *, prefix=False):
    """Disjoint 0.16–0.25 s windows, accounting for variable control cadence."""
    seen = set()
    count = 0
    for i, hit in enumerate(read(match, "hits")):
        if i >= 3*limit:
            break
        frames = hit["frames"][-7:]
        while len(frames) > 1 and elapsed(frames[0], frames[-1]) > .25:
            frames = frames[1:]
        if len(frames) < 3 or elapsed(frames[0], frames[-1]) < .16:
            continue
        wave = frames[0]["wave"]["number"]
        if any(not 1 <= b["tick"] - a["tick"] <= 3 or b["wave"]["number"] != wave or
               not .021 < elapsed(a,b) < .126
               for a, b in zip(frames, frames[1:])):
            continue
        keys = {(wave, f["tick"]) for f in frames}
        if seen & keys:
            continue
        seen.update(keys)
        if prefix:
            past = []
            for f in reversed(hit["frames"][:-len(frames)]):
                next_frame = past[-1] if past else frames[0]
                if f["wave"]["number"] != wave or not 0 < elapsed(f, next_frame) < .16:
                    break
                past.append(f)
            yield list(reversed(past)), frames
        else:
            yield frames
        count += 1
        if count >= limit:
            break


def starts(match, seed, count=24, wave=None, *, contextual=False, horizon=1., recorded=None):
    """Uniform reservoir over periodic samples plus a separate danger stratum."""
    training_folder(match)
    if count < 1:
        raise ValueError("Positive sample count required")
    rng = Random(seed)
    stats = start_stats(match) if contextual else {}
    pool = []
    total = 0
    for frame in read(match, "samples"):
        if wave is not None and frame["wave"]["number"] != wave:
            continue
        if frame["wave"]["time_left"] < horizon or frame["player"]["health"] <= 0:
            continue
        total += 1
        i = rng.randrange(total) if total > count else total - 1
        if i < count:
            if i == len(pool):
                pool.append(scenario([],frame,stats) if contextual else snapshot(frame))
            else:
                pool[i] = scenario([],frame,stats) if contextual else snapshot(frame)
    if wave is None:
        for past,frames in windows(match, max(1, count // 2),prefix=True):
            if frames[0]["wave"]["time_left"] >= horizon:
                if recorded is not None:
                    recorded.append((len(pool),frames))
                pool.append(scenario(past,frames[0],stats) if contextual else snapshot(frames[0]))
    if contextual and (folder(match)[0]/"wave-end.jsonl.gz").is_file():
        choices = []
        limit = max(1, count//2)
        n = 0
        for past,frames in closing_windows(match):
            first = frames[0]
            if wave is not None and first["wave"]["number"] != wave:
                continue
            if first["wave"]["time_left"] < horizon or first["player"]["health"] <= 0:
                continue
            n += 1
            i = rng.randrange(n) if n>limit else n-1
            if i < limit:
                if i == len(choices):
                    choices.append((scenario(past,first,stats),frames))
                else:
                    choices[i] = (scenario(past,first,stats),frames)
        for start,frames in choices:
            if recorded is not None:
                recorded.append((len(pool),frames))
            pool.append(start)
    if not pool:
        raise ValueError(f"No training states for match {match}, wave {wave}")
    return pool
