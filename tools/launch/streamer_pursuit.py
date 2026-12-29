"""Check Pursuer motion along recorded routes, independently of combat RNG."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from tools.launch import bull_continuous as sim
from tools.launch.streamer_shop import RUNS
from v4.practice.runtime import atomic_json


def position(p):
    return np.array([p['x'],p['y']])


def single(wave,arena,player,enemy,velocity):
    row=np.zeros(192,np.float32)
    row[:7]=wave,arena['width'],arena['height'],*player,100,100
    row[13]=row[16]=1
    row[19]=60
    row[24:32]=*enemy-player,*velocity,350,26,18,2
    return row


def sightings(r):
    for e in r['nearby']:
        if e['id']=='pursuer' and e.get('runtime_id') is not None:
            yield e['runtime_id'],(e['hp'],position(r)+[e['dx'],e['dy']],(e['vx'],e['vy']))
    for rid,kind,x,y,vx,vy,hp,_,_ in r.get('reserve',()):
        if kind=='pursuer':
            yield rid,(hp,position(r)+[x,y],(vx,vy))


def tracks(match):
    """Unchanged HP and plausible one-second displacements exclude recycled IDs."""
    last,prior=None,{}
    with (match/'combat.jsonl').open() as stream:
        for r in map(json.loads,stream):
            seen=dict(sightings(r))
            for uid,(hp,end,_) in seen.items():
                if last is None or uid not in prior or r['wave']!=last['wave']:
                    continue
                health,start,v=prior[uid]
                if hp!=health or math.dist(start,end)>480 or abs(last['left']-r['left']-1)>.05:
                    continue
                player=position(last)
                route=np.linspace(player,position(r),sim.HZ+1)[1:]
                yield single(r['wave'],r,player,start,v),route,end
            last,prior=r,seen


def contacts(match):
    """Observed short routes ending near a Pursuer. No simulated shooting here."""
    with (match/'damage.jsonl').open() as stream:
        for d in map(json.loads,stream):
            frames=d.get('frames',[])
            if len(frames)!=7:
                continue
            nearby={e['runtime_id']:math.dist(position(e['position']),position(d['position']))
                    for e in frames[-1]['enemies'] if e['id']=='pursuer'}
            if not nearby or min(nearby.values())>70:
                continue
            uid=min(nearby,key=nearby.get)
            target=next((e for e in frames[0]['enemies'] if e['id']=='pursuer'
                         and e['runtime_id']==uid),None)
            if not target:
                continue
            route=[position(f['player']['position']) for f in frames]+[position(d['position'])]
            row=single(d['wave'],d['arena'],route[0],position(target['position']),position(target['velocity']))
            yield row,route[1:],d['seconds_left']


def predict(lib,examples):
    rows,paths,labels=zip(*examples)
    route=np.ascontiguousarray(paths,np.float32)
    worlds=sim.initialize(lib,np.stack(rows),271)
    xy=np.empty_like(route)
    lib.probe_route(worlds,len(rows),route,route.shape[1],xy)
    return xy,route,np.array(labels)


def assess(lib,paths,hits):
    stats={}
    if paths:
        predicted,_,truth=predict(lib,paths)
        error=np.linalg.norm(predicted[:,-1]-truth,axis=1)
        stats.update(samples=len(error),mean_error=float(error.mean()),median_error=float(np.median(error)))
    if hits:
        predicted,route,left=predict(lib,hits)
        closest=np.linalg.norm(predicted-route,axis=2).min(axis=1)
        stats.update(approaches=len(left),overlaps=int((closest<47).sum()),
                     distances=closest.tolist(),left=left.tolist())
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('baseline',type=Path)
    p.add_argument('runs',nargs='+')
    args=p.parse_args()
    old,new=sim.load(args.baseline),sim.load(args.out/'continuous.so')
    runs={}
    paths,hits=[],[]
    for n in args.runs:
        match=RUNS/n/'match-001'
        a,b=list(tracks(match)),list(contacts(match))
        runs[n]=dict(before=assess(old,a,b),after=assess(new,a,b))
        paths.extend(a)
        hits.extend(b)
    result=dict(before=assess(old,paths,hits),after=assess(new,paths,hits))
    atomic_json(args.out/'pursuit.json',dict(games=runs,**result))
    for k,v in result.items():
        print(k,{key:x for key,x in v.items() if not isinstance(x,list)})


if __name__=='__main__':
    main()
