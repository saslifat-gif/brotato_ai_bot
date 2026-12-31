"""Small, CPU-only paired search over two independent linear policies."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter
from .campaign import Campaign, movement_features, menu_features
from .encounters import REFERENCES

INITIAL = dict(movement=[-7.,-1.,1.2,.6,.24,.32,.1,.2],
               shop=[9.,1.,2.2,1.1,1.,2.,1.35,1.,.8,1.1,-1.1,.4])


def choose(weights,features,mask):
    scores = (sum(a*b for a,b in zip(weights,row)) for row in features)
    return max((s,-i) for i,s in enumerate(scores) if mask[i])[1]*-1


def play(match,seed,weights,until=20,purchase=True):
    game = Campaign(match,seed,until)
    calls,seconds = Counter(),Counter()
    reward = 0.
    while game.phase!="done":
        start = perf_counter()
        if game.phase=="combat":
            who = "movement"
            features = movement_features(game.battle.state,game.previous)
        else:
            who = "shop"
            features = menu_features(game.menu)
        a = choose(weights[who],features,game.mask())
        if game.phase=="shop" and not purchase:
            a = 5
        calls[who] += 1
        seconds[who] += perf_counter()-start
        reward += game.step(a)
    return dict(**game.describe(),score=reward,calls=dict(calls),
                latency_ms={k:round(1000*seconds[k]/v,5) for k,v in calls.items()},
                fallback_calls=0,checkpoint_source="offline_linear")


def summary(r):
    waves = r["waves"]
    return dict(seed=r["seed"],outcome=r["outcome"],score=round(r["score"],6),
                wave=waves[-1]["wave"],hp=waves[-1]["hp"],cash=waves[-1]["cash"],
                damage=sum(w["damage_taken"] for w in waves),kills=sum(w["kills"] for w in waves),
                materials=sum(w["materials_picked_up"] for w in waves),
                purchases=sum(e["role"]=="buy" for e in r["events"]),
                bosses=waves[-1]["bosses_killed"],calls=r["calls"],latency_ms=r["latency_ms"])


def search(match,seed,initial,pairs,until):
    rng = Random(f"train/{seed}")
    current = initial
    log = []
    for i in range(pairs):
        trial = seed-1-i
        delta = {k:[rng.gauss(0,.15*max(.4,abs(v))) for v in vec] for k,vec in current.items()}
        def shifted(sign):
            return {k:[v+sign*d for v,d in zip(vec,delta[k])] for k,vec in current.items()}
        plus,minus = (summary(play(match,trial,shifted(sign),until)) for sign in (1,-1))
        direction = (plus["score"]>minus["score"])-(plus["score"]<minus["score"])
        log.append(dict(plus=plus,minus=minus,direction=direction))
        current = shifted(.5*direction)
        print("Training pair",i+1,"seed",trial,"direction",direction,flush=True)
    return current,log


def save(path,value):
    with path.open("x",encoding="utf8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def load_policies(directory):
    if not directory:
        return INITIAL
    weights = {k:json.loads((directory/(k+".json")).read_bytes()) for k in INITIAL}
    for k,vec in weights.items():
        if (not isinstance(vec,list) or len(vec)!=len(INITIAL[k])
                or not all(type(v) in (int,float) and isfinite(v) for v in vec)):
            raise ValueError("Invalid local linear policy")
    return weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--match",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--until",type=int,default=20,choices=range(1,21))
    p.add_argument("--train-pairs",type=int,default=0)
    p.add_argument("--train-until",type=int,default=20,choices=range(2,21))
    p.add_argument("--policies",type=Path)
    p.add_argument("--compare",type=Path)
    args = p.parse_args()
    if args.train_pairs<0 or not 1<=args.count<=128:
        p.error("Invalid batch size")
    if args.compare and args.train_pairs:
        p.error("Choose either a fixed comparison or training")
    try:
        initial = load_policies(args.policies)
        comparison = load_policies(args.compare) if args.compare else None
    except (OSError,ValueError) as error:
        p.error(str(error))
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    if comparison:
        trained,log = comparison,[]
    else:
        trained,log = search(args.match,args.seed,initial,args.train_pairs,args.train_until)
    for k,vec in trained.items():
        save(out/(k+".json"),vec)
    rows = []
    for seed in range(args.seed,args.seed+args.count):
        row = {}
        for name,weights in (("initial",initial),("candidate",trained)) if (log or comparison) else (("policy",initial),):
            result = play(args.match,seed,weights,args.until)
            save(out/f"{name}-{seed}.json",result)
            row[name] = summary(result)
            print(name,seed,result["outcome"],"wave",row[name]["wave"],flush=True)
        rows.append(row)
    save(out/"report.json",dict(source="offline_simulation",revision=args.revision,
         simulator="common_campaign_v1.1",character=result["character"],danger=result["danger"],
         opening_match=args.match,roster_match=REFERENCES[result["danger"]],until=args.until,
         training_until=args.train_until if log else None,initial=initial,weights=trained,training=log,
         initial_source=args.policies.name if args.policies else "builtin",
         comparison_source=args.compare.name if args.compare else None,
         evaluation=rows,parameters={k:len(vec) for k,vec in trained.items()}))


if __name__=="__main__":
    main()
