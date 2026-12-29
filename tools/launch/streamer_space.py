"""Check real frozen arena actors on the same late-wave pressure samples."""
import json
from pathlib import Path
import numpy as np
import torch
from tools.launch.streamer_arena import collect,sim,utility,load_candidate
from tools.launch.bull_cycle import load_temporal_checkpoint
from tools.launch.streamer_shop import BASE
from v4.practice.runtime import atomic_json,digest,weights


def space_trial(lib,model,rows,seed,seconds=10):
    rng=np.random.default_rng(seed)
    worlds=sim.initialize(lib,rows,seed)
    near=np.zeros(len(rows))
    exposed=np.zeros(len(rows))
    ticks=sim.HZ*seconds
    for _ in range(ticks):
        obs=sim.observe(lib,worlds)
        alive=obs[:,4]>0
        edge=np.min((1-np.abs(obs[:,:2]))*rows[:,1:3]/2,axis=1)
        near+=alive & (edge<60)
        exposed+=alive
        logits=sim.policy_eval(model,obs)
        actions=(logits+rng.gumbel(size=logits.shape)).argmax(1).astype(np.int32)
        lib.step_batch(worlds,len(rows),actions)
    vals=sim.results(lib,worlds,ticks)
    edge=near/np.maximum(exposed,1)
    scores=np.zeros(len(rows))
    for w in np.unique(rows[:,0]):
        mask=rows[:,0]==w
        scores[mask]=utility(vals[mask],int(w),seconds)
    return np.column_stack((vals[:,1],edge,vals[:,3],vals[:,6],vals[:,7],scores))


def compare_late(out,checkpoints,*,wave=14,repeats=5):
    torch.set_num_threads(1)
    rows=collect([out.name],10)[0]
    rows=rows[rows[:,0]==wave].copy()
    lib=sim.load(out/'continuous.so')
    report=[]
    for item in checkpoints:
        path=Path(item['path'])
        model=load_candidate(item)
        group=[space_trial(lib,model,rows,714213+i) for i in range(repeats)]
        result=dict(zip(('survival','edge','loss','kills','wallet','score'),np.vstack(group).mean(0)))
        report.append(dict(checkpoint=item['path'],wave=wave,starts=len(rows),repeats=repeats,**result))
        print(path.parent.name, np.around(np.vstack(group).mean(0),4),flush=True)
    atomic_json(out/'late-comparison.json',report)
    return report
