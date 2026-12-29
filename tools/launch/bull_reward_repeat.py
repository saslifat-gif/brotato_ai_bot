"""Re-train a fixed reward challenger against the control on new matched seeds."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from tools.launch.bull_cycle import ARENA, train_one
from tools.launch.bull_continuous import collect, distill, load
from tools.launch.bull_continuous_eval import trial
from tools.launch.bull_cycle_eval import report, scored
from tools.launch.bull_reward_sweep import paired, transformed, verified
from v4.practice.runtime import atomic_json
from v4.live_storage import require_arena_space


def run(original, out, name, extra, seeds, n):
    require_arena_space(out)
    prior = json.loads((original/'training.json').read_text())
    scores = json.loads((original/'scores.json').read_text())
    matches = scores['runs'] + scores['confirmation'] + [extra]
    if set(matches) & set(prior['training_runs']) or len(set(matches)) != len(matches):
        raise ValueError('Recordings must be disjoint')
    if prior['seed'] in seeds or len(set(seeds)) != len(seeds) or name=='control':
        raise ValueError('Expected new seeds and a challenger')
    source = prior['source']
    model = verified(source)
    pool = collect(prior['training_runs'])[0]
    seconds = scores['horizon']
    rows, _, _, groups = collect(matches,seconds)
    lib = load(ARENA/'continuous.so')
    teacher = distill(lib,pool,model)
    out.mkdir(exist_ok=False,parents=True)
    trials = []
    values = {key:[] for key in ('incumbent','control',name)}
    indices = []
    for seed in seeds:
        rng = np.random.default_rng(seed+3000001)
        # Equal representation of each recording within a repeat.
        ix = np.concatenate([rng.choice(np.flatnonzero(groups==g),n,replace=False)
                             for g in range(len(matches))])
        indices.append(ix)
        stats = {}
        for key in values:
            candidate = model
            if key!='incumbent':
                folder = out/f'{seed}-{key}'
                folder.mkdir()
                experiment = train_one(lib,model,pool,folder,seed,prior['starts'],prior['generations'],
                                       reward=prior['experiments'][key]['reward'],teacher=teacher,save=False)
                atomic_json(folder/'training.json',experiment)
                candidate = transformed(source,experiment)
            data = scored(trial(lib,candidate,rows[ix],seconds,seed+4000001).astype(float),rows[ix],seconds)
            values[key].append(data)
            stats[key] = report(data)
            print('Evaluation',seed,key,stats[key],flush=True)
        trials.append(stats)
        atomic_json(out/'progress.json',trials)
    combined = {key:np.vstack(stack) for key,stack in values.items()}
    group = groups[np.concatenate(indices)]
    summary = dict(matches=matches,starts_per_match=n,seeds=seeds,challenger=name,
                   starts_per_run=prior['starts'],training_episodes=2*len(seeds)*prior['starts'],
                   paired_tests=len(group),horizon=seconds,per_seed=trials,
                   means={key:report(v) for key,v in combined.items()},
                   intervals={key:paired(combined[key],combined[name],group)
                              for key in ('incumbent','control')})
    np.savez_compressed(out/'pairs.npz',**combined,groups=group,indices=indices)
    atomic_json(out/'scores.json',summary)
    print(summary['means'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('name')
    p.add_argument('extra')
    args = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.original,args.out,args.name,args.extra,[851221,951229,1051231,1151247],25)
