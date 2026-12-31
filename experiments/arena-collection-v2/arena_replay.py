"""Offline Streamer telemetry replay. Next observations are labels only."""
from math import hypot, sqrt, cos, sin
from statistics import median
from arena_audit import load, write, OUT

def relative(frame, obj, field):
    return tuple(obj[field][k]-frame["player"][field][k] for k in "xy")

def onset(x,y,u,v,r,dt):
    c=x*x+y*y-r*r
    if c<=0:
        return 0.
    a=u*u+v*v
    b=x*u+y*v
    disc=b*b-a*c
    if b>=0 or disc<0:
        return None
    t=c/(-b+sqrt(disc))
    return t if t<=dt else None

def bodies(frame):
    return {o["runtime_id"]:o for o in frame["enemies"]
            if o["size_known"] and o["shape"]=="circle"}

def steering(x,y,obj):
    """Halfway between reported motion and pursuit at unchanged target speed."""
    vx,vy=(obj["velocity"][k] for k in "xy")
    if obj["id"]!="chaser" or not hypot(x,y):
        return 0.,0.
    scale=hypot(vx,vy)/hypot(x,y)
    return -(scale*x+vx)/2,-(scale*y+vy)/2

def intervals(hits):
    seen=set()
    for h in hits:
        for f,g in zip(h["frames"],h["frames"][1:]):
            key=f["tick"],g["tick"]
            if key in seen:
                continue
            seen.add(key)
            dt=(g["published_at_ms"]-f["published_at_ms"])/1000
            ticks=g["tick"]-f["tick"]
            assert dt>0 and ticks>0
            before,after=bodies(f),bodies(g)
            row=dict(start=key[0],end=key[1],ticks=ticks,ms=dt*1000,
                     requested=f["requested"],applied=f["applied"],
                     missing=len(before.keys()-after.keys()),new=len(after.keys()-before.keys()))
            estimates={"fixed":[],"ticks":[],"clock":[],"pursuit":[],"segment":[]}
            errors={k:[] for k in estimates if k!="segment"}
            for rid,o in before.items():
                if rid not in after:
                    continue
                x,y=relative(f,o,"position")
                u,v=relative(f,o,"velocity")
                X,Y=relative(g,after[rid],"position")
                r=f["player"]["radius"]+o["radius"]
                if hypot(x,y)-r>120:
                    continue
                for tag,d in (("fixed",1/24),("ticks",ticks/24),("clock",dt),("pursuit",dt)):
                    du,dv=steering(x,y,o) if tag=="pursuit" else (0,0)
                    errors[tag].append(hypot(x+d*(u+du)-X,y+d*(v+dv)-Y))
                    t=onset(x,y,u+du,v+dv,r,d)
                    if t is not None:
                        estimates[tag].append((t,rid))
                t=onset(x,y,(X-x)/dt,(Y-y)/dt,r,dt)
                if t is not None:
                    estimates["segment"].append((t,rid))
            row["tracked"]=len(errors["fixed"])
            for tag,values in estimates.items():
                row[tag+"_ms"]=round(min(values)[0]*1000,3) if values else ""
                row[tag+"_ids"]=" ".join(sorted(i for _,i in values))
                if tag in errors:
                    row[tag+"_error"]=median(errors[tag]) if errors[tag] else ""
            yield row

def slash_gap(f,o,pose):
    _,x,y,w,h=pose
    p=f["player"]
    x-=p["position"]["x"]
    y-=p["position"]["y"]
    c,s=cos(o["rotation"]),sin(o["rotation"])
    return hypot(max(0,abs(x*c+y*s)-w),max(0,abs(y*c-x*s)-h))-p["radius"]

def slashes(hits):
    for h in hits:
        f=h["frames"][-1]
        static=[]
        animated=[]
        for o in f["attack_indicators"]:
            if not o["active"] or not o.get("slash_frames"):
                continue
            static.append(slash_gap(f,o,(0,o["position"]["x"],o["position"]["y"],o["width"]/2,o["height"]/2)))
            poses=[p for p in o["slash_frames"] if p[0]<=0]
            if poses:
                animated.append(slash_gap(f,o,max(poses)))
        yield dict(tick=f["tick"],lost=h["lost"],active=len(static),
                   static_gap=min(static,default=""),animated_gap=min(animated,default=""))

def main():
    OUT.mkdir(exist_ok=True)
    hs=load("Nightmare-Dots","hits")
    wave=lambda n:[h for h in hs if h["frames"][-1]["wave"]["number"]==n]
    for h in wave(10):
        for f in h["frames"]:
            assert [o["id"] for o in f["combat"]["weapons"]]==["weapon_slingshot"]*6
    rows=list(intervals(wave(10)))
    write("timing.csv",rows)
    write("slashes.csv",list(slashes(wave(7))))
    summarize(rows)
    other=load("trial-local/match-one","hits")
    print("Separate completed Streamer run, waves 7-9")
    rows=list(intervals(other))
    write("timing-match-one.csv",rows)
    summarize(rows)

def summarize(rows):
    for group in (rows,[r for r in rows if r["ticks"]>1],[r for r in rows if r["ticks"]==1]):
        print("intervals",len(group),"with near bodies",sum(bool(r["tracked"]) for r in group))
        if not any(r["tracked"] for r in group):
            continue
        for tag in ("fixed","ticks","clock","pursuit"):
            tp=fp=fn=0
            for r in group:
                expected=set(r["segment_ids"].split())
                pred=set(r[tag+"_ids"].split())
                tp+=len(expected&pred)
                fp+=len(pred-expected)
                fn+=len(expected-pred)
            print(tag,"median error",median(r[tag+"_error"] for r in group if r["tracked"]),"TP FP FN",tp,fp,fn)

if __name__=="__main__":
    main()
