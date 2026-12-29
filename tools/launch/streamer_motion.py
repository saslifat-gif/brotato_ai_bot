"""Separate command timing error from combat error in offline replays."""
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from tools.launch.control_timing import adjacent,samples
from tools.launch.streamer_arena import collect,sim
from tools.launch.streamer_parallel import parallel
from tools.launch.streamer_replay import compare,forecast
from tools.launch.streamer_shop import RUNS
from v4.practice.runtime import atomic_json


def frame_commands(records,ticks,frames):
    """Inputs start after acceptance. Displacements are labels only."""
    lookup={t:i for i,t in enumerate(ticks)}
    actions=np.full((len(ticks),frames),-1,np.int32)
    moves=np.full((len(ticks),2),np.nan)
    for _,group in groupby(records,key=lambda d:d['wave']):
        seq=list(group)
        first=seq[0]['frame']
        length=seq[-1]['next_frame']-first
        if not 0<length<12000:
            continue
        a=np.full(length,-1,np.int32)
        offsets=np.zeros((length,2))
        for prev,r in zip(seq,seq[1:]):
            if not adjacent(prev,r) or r['physics_hz']!=60:
                continue
            start,accept,end=[r[k]-first for k in ('frame','accepted_frame','next_frame')]
            if not (0<=start<=accept<end<=length and
                    0<=prev['action']<9 and 0<=r['action']<9):
                continue
            a[start:accept]=prev['action']
            a[accept:end]=r['action']
            # Interpolate only if the endpoint falls between two samples.
            offsets[start:end]=np.array([r['dx'],r['dy']])/(end-start)
        for r in seq:
            i=lookup.get(r['tick'])
            if i is None:
                continue
            start=r['frame']-first
            stop=start+frames
            if 0<=start and stop<=length and (a[start:stop]>=0).all():
                actions[i]=a[start:stop]
                moves[i]=offsets[start:stop].sum(0)
    return actions,moves


def timed(lib,rows,commands,seeds,*,income=None,drops=None):
    if (commands.ndim!=2 or len(commands)!=len(rows) or commands.shape[1]%60
            or not commands.shape[1] or (commands<0).any() or (commands>8).any()):
        raise ValueError('Expected complete 60 Hz commands')
    ticks=commands.shape[1]//60*sim.HZ
    total=np.zeros((len(rows),4))
    if drops is not None:
        opening=np.empty(len(rows),np.float32)
        closing=np.empty_like(opening)
    for seed in seeds:
        worlds=sim.initialize(lib,rows,seed)
        if drops is not None:
            lib.loose_materials(worlds,len(rows),opening)
        lib.replay_commands(worlds,len(rows),commands,ticks)
        values=sim.results(lib,worlds,ticks)
        total+=values[:,[3,4,6,7]]
        if income is not None:
            income+=values[:,9]/len(seeds)
        if drops is not None:
            lib.loose_materials(worlds,len(rows),closing)
            # Pickups include loose materials already present at the start.
            # Instant attraction contributes to both generation and pickup.
            drops+=(closing-opening+values[:,7]-values[:,9])/len(seeds)
    return total/len(seeds)


def motion_error(lib,rows,coarse,commands,truth):
    # Empty arenas with the original speed, wallet, bounds and position.
    # Hold speed constant so a pickup cannot mask a motion error.
    r=np.zeros_like(rows)
    r[:,:8]=rows[:,:8]
    r[:,17]=rows[:,17]
    r[:,19]=rows[:,19]
    r[:,20]=1
    r[:,23]=len(coarse)+1
    initial=sim.initialize(lib,r,77)
    old,new=initial.copy(),initial.copy()
    for step in coarse:
        lib.step_batch(old,len(rows),step)
    lib.replay_commands(new,len(rows),commands,len(coarse))
    def error(world):
        xy=(sim.observe(lib,world)[:,:2]+1)*r[:,1:3]/2
        return np.linalg.norm(xy-r[:,3:5]-truth,axis=1)
    return np.stack([error(old),error(new)],axis=1)


def trial(lib,name,seconds,seeds):
    ticks=[]
    rows,actions,real,_=collect([name],seconds,ticks=ticks)
    path=RUNS/name/'match-001/control-timing.jsonl'
    held,labels=frame_commands(samples(path),ticks,seconds*60)
    valid=np.isfinite(real).all(1)&np.isfinite(labels).all(1)
    if not valid.any():
        raise ValueError(f'No complete recorded input intervals in {name}')
    r,held=rows[valid],held[valid]
    coarse=actions[:,valid].copy()
    errors=motion_error(lib,r,coarse,held,labels[valid])
    return (r,real[valid]*seconds,forecast(lib,r,coarse,seeds),timed(lib,r,held,seeds),errors)


def summary(rows,actual,before,after,errors):
    return dict(samples=compare(rows,actual,before,after),
                mean_position_error=errors.mean(0).tolist(),
                median_position_error=np.median(errors,axis=0).tolist(),
                p90_position_error=np.percentile(errors,90,axis=0).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('runs',nargs='+')
    p.add_argument('--seconds',type=int,choices=(1,5,10),default=5)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    lib=sim.build(args.out,streamer=True)
    seeds=[3601+137*i for i in range(8)]
    data=list(parallel(lambda n:trial(lib,n,args.seconds,seeds),args.runs,workers=3))
    report=summary(*(np.concatenate(g) for g in zip(*data)))
    report.update(games={n:summary(*d) for n,d in zip(args.runs,data)},seeds=seeds,
                  seconds=args.seconds,commands_hz=[24,60],columns=['hp_lost','healed','kills','wallet'])
    atomic_json(args.out/'motion.json',report)
    print('Average position errors',report['mean_position_error'])
    print('Combat',report['samples']['all'])


if __name__=='__main__':
    main()
