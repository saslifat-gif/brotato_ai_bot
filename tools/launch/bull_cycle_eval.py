"""Compare complete Bull checkpoints and keep the winner offline."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from brotato_ai.training.checkpoints import load_temporal_checkpoint
from tools.launch.bull_continuous import LIVE, METRICS, collect, load
from tools.launch.bull_continuous_eval import bootstrap, trial
from tools.launch.bull_cycle import ARENA, WAVES, utility
from v4.practice.runtime import atomic_json, digest, weights


def scored(values, rows, seconds):
    scored = values.copy()
    for w in WAVES:
        select = rows[:,0]==w
        scored[select,0] = utility(values[select],w,seconds)
    return scored


def report(values):
    return dict(zip(('utility',*METRICS[1:]), values.mean(0).tolist()))


def select(comparison, anchor='arena'):
    # Compare matched episodes. Avoid promotion on a score gain with a
    # survival loss over one point or a reversal on the last match.
    best = anchor
    for name, result in comparison.items():
        if (result['selection']['utility']>comparison[best]['selection']['utility']
                and result['selection']['survival']>=comparison[anchor]['selection']['survival']-.01
                and result['utility_interval'][0]>0
                and result['confirmation']['utility']>=comparison[anchor]['confirmation']['utility']
                and result['confirmation']['survival']>=comparison[anchor]['confirmation']['survival']-.01):
            best = name
    return best


def run(out, seed, repeats, horizon):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=perf_counter()
    training=json.loads((out/'training.json').read_text())
    tested=json.loads((ARENA/'evaluation-10s.json').read_text())['runs']
    names=tested+['20261228-230400-bzopes_g']
    if set(names)&set(training['training_runs']):
        raise ValueError('Training and evaluation matches overlap')
    rows,_,_,groups=collect(names,horizon)
    choose=groups<len(tested)
    lib=load(ARENA/'continuous.so')
    candidates={'arena':ARENA/'bull.zip','live':Path(training['source']),'offline':out/'offline.zip'}
    samples={}
    stats={}
    print('Selection and confirmation snapshots',choose.sum(),(~choose).sum(),flush=True)
    for name,path in candidates.items():
        model=load_temporal_checkpoint(path,device='cpu')
        key=weights(model)
        if name!='arena' and key!=training['initial' if name=='live' else 'final']:
            raise ValueError('Checkpoint mismatch')
        runs=[]
        for k in range(repeats):
            values=trial(lib,model,rows,horizon,seed+k,pause=.015)
            runs.append(values)
            print(name,k+1,np.round(values.mean(0),3),round(perf_counter()-started,2),flush=True)
        samples[name]=np.stack(runs)
        averages=scored(samples[name].mean(0,dtype=np.float64),rows,horizon)
        if name=='arena':
            anchor=averages
        intervals=bootstrap(anchor[choose],averages[choose],groups[choose])
        stats[name]=dict(path=str(path),weights=key,sha256=digest(path),
                         selection=report(averages[choose]),confirmation=report(averages[~choose]),
                         combined=report(averages),utility_interval=intervals['reward'],
                         survival_interval=intervals['survival'],materials_interval=intervals['wallet'],
                         by_wave={str(w):report(averages[rows[:,0]==w]) for w in WAVES})
    winner=select(stats)
    np.savez_compressed(out/'pairs.npz',**samples,group=groups,wave=rows[:,0],names=METRICS)
    summary=dict(matches=names,confirmation=names[-1],selection_n=int(choose.sum()),
                 confirmation_n=int((~choose).sum()),seed=seed,repeats=repeats,horizon=horizon,
                 paired_episodes=len(rows)*repeats,results=stats,winner=winner,
                 elapsed=perf_counter()-started)
    atomic_json(out/'scores.json',summary)
    atomic_json(out/'best.json',dict(winner=winner,**stats[winner]))
    print('Best retained offline',winner,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seed',type=int,default=63172)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--horizon',type=int,default=10)
    args=p.parse_args()
    run(args.out,args.seed,args.repeats,args.horizon)
