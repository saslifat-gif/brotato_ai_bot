"""Compare the top training reward, the control and the incumbent on a new match."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.launch.bull_reward_sweep import (ARENA, atomic_json, collect, load, report, scored,
                                            transformed, trial, verified, weights)


def check(out, name, repeats=3):
    training = json.loads((out/'training.json').read_text())
    scores = json.loads((out/'scores.json').read_text())
    if name in training['training_runs'] + scores['runs'] + scores['confirmation']:
        raise ValueError('The additional recording must be unused')
    label = max((k for k in training['experiments'] if k!='control'),
                key=lambda k:scores['results'][k]['selection']['utility'])
    seconds = scores['horizon']
    rows = collect([name],seconds)[0]
    lib = load(ARENA/'continuous.so')
    seeds = [scores['seed']+i+100 for i in range(repeats)]
    results = {}
    samples = {}
    for key in ('incumbent','control',label):
        model = (verified(training['incumbent']) if key=='incumbent' else
                 transformed(training['source'],training['experiments'][key]))
        if weights(model)!=scores['results'][key]['weights']:
            raise ValueError('Weights changed')
        values = np.stack([scored(trial(lib,model,rows,seconds,seed).astype(float),rows,seconds)
                           for seed in seeds])
        samples[key] = values
        results[key] = dict(mean=report(values.mean(0)),by_seed=[report(v) for v in values])
        print(key, results[key]['mean'],flush=True)
    np.savez_compressed(out/f'fresh-{name}.npz',wave=rows[:,0],**samples)
    atomic_json(out/f'fresh-{name}.json',dict(run=name,seeds=seeds,starts=len(rows),
                episodes=len(rows)*repeats,horizon=seconds,challenger=label,results=results))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('name')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check(args.out,args.name)
