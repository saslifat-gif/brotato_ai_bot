"""Seeded spawn plans from completed training recordings, grouped by difficulty."""
from collections import Counter,defaultdict
from functools import lru_cache
from math import hypot,ceil
from random import Random
from statistics import median
from .records import read, training_folder
from .motion import xy

# One complete reference for each represented difficulty. Character and purchases
# come from the caller, never copied from these wave schedules.
REFERENCES = (1,11,15,16,19,21)


@lru_cache(maxsize=6)
def reference(danger):
    if not 0<=danger<len(REFERENCES):
        raise ValueError("No complete training schedule for this danger")
    match = REFERENCES[danger]
    _,meta = training_folder(match)
    if meta["danger"]!=danger or meta["wave"]!=20 or not meta["victory"]:
        raise ValueError("Missing verified reference campaign")
    plans = {}
    for f in read(match,"samples"):
        wave = f["wave"]
        w = wave["number"]
        duration = wave["duration"]
        t = duration-wave["time_left"]
        plan = plans.setdefault(w,dict(duration=duration,horde=wave["is_horde"],
            arena=f["arena"],arrival=Counter(),weights=Counter(),templates=defaultdict(list),
            majors={},until=0.,peak=0,active=set()))
        alive = set()
        for o in f["enemies"]:
            key = (o["runtime_id"],o["id"])
            alive.add(key)
            major = o.get("is_elite") or o.get("is_boss")
            if major:
                plan["majors"].setdefault(o["id"],max(0,t-.25))
            elif key not in plan["active"]:
                plan["weights"][o["id"]] += 1
            plan["templates"][o["id"]].append((o["max_health"],o["radius"],
                o["contact_damage"],hypot(*xy(o,"velocity")),o["is_boss"],o["is_elite"]))
        plan["active"] = alive
        # Some runtime IDs are recycled. Estimate arrivals from population balance.
        population = f["counters"]["kills"]+len(alive)
        plan["arrival"][min(ceil(duration/5)-1,int(t/5))] += max(0,population-plan["peak"])
        plan["peak"] = max(population,plan["peak"])
        plan["until"] = max(plan["until"],t)
    if set(plans)!=set(range(1,21)):
        raise ValueError("Missing wave samples")
    for plan in plans.values():
        for name,rows in list(plan["templates"].items()):
            hp,radius,damage,speeds,boss,elite = zip(*rows)
            speed = median([v for v in speeds if 70<v<650] or [240])
            plan["templates"][name] = dict(id=name,max_health=median(hp),radius=median(radius),
                contact_damage=max(1,median(damage)),speed=speed,is_elite=any(elite),is_boss=any(boss))
        if not plan["weights"]:
            raise ValueError("No regular enemy samples for a wave")
    return plans


def schedule(plan,seed,wave,extra):
    rng = Random(f"{seed}/spawns/{wave}")
    names,weights = zip(*plan["weights"].items())
    events = [(time,name) for name,time in plan["majors"].items()]
    for i in range(ceil(plan["duration"]/5)):
        count = plan["arrival"][i]
        if i*5 >= plan["until"]:
            # Early boss kills can censor the remainder of the final wave.
            count = round(plan["peak"]*5/max(5,plan["until"]))
        if i==0:
            count = max(0,count-len(plan["majors"]))
        for name in rng.choices(names,weights,k=max(0,round(count*(1+extra/100)))):
            events.append((5*i+rng.random()*5,name))
    events.sort()
    return [(time,plan["templates"][name],rng.random(),rng.random()) for time,name in events]
