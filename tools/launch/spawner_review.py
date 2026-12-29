"""Review recorded Spawner encounters without changing decisions or the save.

Enemy nodes can be reused after death. Require three new lifetimes
close to one observed Spawner death. The game does not report parent IDs,
so even complete groups are observational matches.
"""
from __future__ import annotations

from collections import defaultdict
from math import hypot


def groups(samples, damage=()):
    """Return one record per observed split, including excluded groups.

    Compare position at the first new arrivals to range at the original split.
    Count observed death signals up to 2.3 s later. Match exact wave numbers
    because the timer and IDs can repeat. A missing follow-up is unknown.
    """
    by_wave = defaultdict(list)
    hits = defaultdict(list)
    for s in samples:
        if s["left"] > 0:
            by_wave[s["wave"]].append(s)
    for d in damage:
        hits[d["wave"]].append(d)
    for wave, frames in by_wave.items():
        frames.sort(key=lambda f: -f["left"])
        first, fallen, parents = {}, {}, {}
        life = defaultdict(int)
        for s in frames:
            for tag, x, y in s["targets"]:
                first.setdefault((tag, life[tag]), (s["left"], x, y))
            for tag, kind, x, y in s["deaths"]:
                uid = (tag, life[tag])
                if kind == "spawner":
                    parents[uid] = (s, x, y)
                elif kind == "junkie":
                    first.setdefault(uid, (s["left"], x, y))
                    fallen[uid] = s["left"]
                life[tag] += 1
        for key, (s, x, y) in parents.items():
            start = s["left"]
            r = dict(wave=wave, left=start, parent=key, warnings=s["warnings"],
                     distance=round(hypot(s["x"]-x, s["y"]-y), 1), reach=s["range"])
            if any(other != key and abs(u["left"]-start) <= .5
                   and hypot(x-a, y-b) < 300 for other, (u, a, b) in parents.items()):
                yield dict(r, reason="overlap")
                continue
            # W14 on Masochist showed a delay of 1.00–1.14 seconds
            # before the first four isolated groups became visible.
            kids = [tag for tag, (t, a, b) in first.items()
                    if .85 <= start-t <= 1.32 and hypot(x-a, y-b) <= 150]
            if len(kids) != 3:
                yield dict(r, reason="uncertain", candidates=len(kids))
                continue
            if start <= 2.45 or not s["range"] or r["distance"] > s["range"]:
                yield dict(r, reason="timer_or_distance")
                continue
            later = [f for f in frames if 0 < start-f["left"] <= 2.42]
            arrival = max(first[tag][0] for tag in kids)
            post = min(later, key=lambda f: abs(f["left"]-arrival))
            end = min(later, key=lambda f: abs(start-f["left"]-2.3), default=None)
            if end is None or abs(start-end["left"]-2.3) > .12:
                yield dict(r, reason="partial")
                continue
            near = hypot(post["x"]-x, post["y"]-y) <= s["range"]
            # A single stop input might be a dodge. Report time at rest
            # separately so a moving melee pass does not count as a stop.
            pause = 0.
            prev = start
            for f in later:
                if f["left"] < arrival:
                    break
                if f.get("action") == 0 and prev-f["left"] <= .12:
                    pause += prev-f["left"]
                prev = f["left"]
            lost = sum(d["lost"] for d in hits[wave] if 0 < start-d["seconds_left"] <= 2.3)
            gain = None if None in (s["wallet"], end["wallet"]) else end["wallet"]-s["wallet"]
            yield dict(r, reason="near" if near else "away", stopped=round(pause, 3),
                       arrival_delay=round(start-arrival, 3),
                       deaths=sum(tag in fallen and 0 <= start-fallen[tag] <= 2.3 for tag in kids),
                       hp_lost=lost, wallet_delta=gain)

