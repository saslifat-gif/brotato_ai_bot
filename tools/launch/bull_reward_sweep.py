"""Swap Bull reward coefficients under matched training and validation conditions."""
import argparse
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from brotato_ai.training.checkpoints import load_temporal_checkpoint
from tools.launch.bull_continuous import (LIVE, apply_delta, basis, collect, distill, load)
from tools.launch.bull_continuous_eval import bootstrap, trial
from tools.launch.bull_cycle import ARENA, STANDARD, train_one
from tools.launch.bull_cycle_eval import scored, report
from v4.practice.runtime import atomic_json, digest, weights
from v4.live_storage import require_arena_space

FIRST = Path('models/arena/alternate-01')


def profiles(round_number=0):
    # Repeat the control and the leading mix, rotating the opposite corners.
    grids = [((1., 2.), (.15, .8), (.45, .95)),
             ((1., 1.5), (.35, .8), (.60, .95)),
             ((1., 2.5), (.8, 1.2), (.75, .95))]
    grid = grids[round_number % len(grids)]
    return {'control': STANDARD, **{f'swap{i+1}': combo
                                    for i, combo in enumerate(product(*grid))}}


def describe(reward):
    survival, health, income = reward
    return dict(survival=survival, hp=health, materials=income, kills=round(1-income,6))


def verified(row):
    path = Path(row['path'])
    if digest(path) != row['sha256']:
        raise ValueError('Invalid archive')
    model = load_temporal_checkpoint(path,device='cpu')
    if weights(model) != row['weights']:
        raise ValueError('Invalid policy')
    return model


def live_source(name):
    parent = LIVE/name
    check = json.loads((parent/'integrity.json').read_text())
    game = json.loads((parent/'verified-game.json').read_text())
    run = check['arena_trial']
    if (game['character']!='character_bull' or game['danger']!=5 or not run['reload']
            or run['updates']!=check['updates'] or not check['reload']):
        raise ValueError('Expected a completed Bull D5 trial')
    path = parent/'arena_final.zip'
    return dict(path=str(path),weights=run['final'],sha256=digest(path)), game


def fit(out, best, parent, seed, starts, generations, *, arena_only=False):
    require_arena_space(out)
    started = perf_counter()
    incumbent = json.loads(best.read_text())
    source = incumbent
    round_number = 0
    runs = json.loads((FIRST/'training.json').read_text())['training_runs']
    if parent:
        if arena_only:
            game = json.loads((LIVE/parent/'verified-game.json').read_text())
            if (game['session'] != parent or game['character'] != 'character_bull'
                    or game['danger'] != 5 or game['result'] not in ('death','victory')):
                raise ValueError('Expected the last completed Bull game')
        else:
            source, game = live_source(parent)
        round_number = game['game']
        if game['wave'] >= 8 and parent not in runs:
            runs.append(parent)
    model = verified(source)
    lib = load(ARENA/'continuous.so')
    pool = collect(runs)[0]
    teacher = distill(lib, pool, model)
    experiments = {}
    out.mkdir(parents=True, exist_ok=False)
    for label, combo in profiles(round_number).items():
        folder = out/label
        folder.mkdir()
        print('Reward',label,describe(combo),flush=True)
        experiments[label] = train_one(lib,model,pool,folder,seed,starts,generations,
                                       reward=combo,teacher=teacher,save=False)
        atomic_json(folder/'training.json',experiments[label])
    data = dict(incumbent=incumbent,source=source,parent=parent,training_runs=runs,
                experiments=experiments,arena_only=arena_only,round_number=round_number,seed=seed,starts=starts,generations=generations,
                seconds=perf_counter()-started)
    atomic_json(out/'training.json',data)
    return data


def transformed(source, experiment):
    model = verified(source)
    apply_delta(model, np.einsum('j,jkl->kl', experiment['theta'], basis()))
    return model


def paired(before, after, groups):
    bounds = bootstrap(before,after,groups)
    return dict(utility=bounds['reward'], survival=bounds['survival'],
                wallet=bounds['wallet'], kills=bounds['kills'])


def eligible(baseline, challenger, interval):
    return (challenger['utility'] > baseline['utility'] and interval[0] > 0 and
            challenger['survival'] >= baseline['survival'] - .01)


def evaluate(out, data, *, limit=0, seconds=10):
    started = perf_counter()
    seed = data['seed'] + 1000003
    lib = load(ARENA/'continuous.so')
    tests = json.loads((ARENA/'evaluation-10s.json').read_text())['runs']
    confirmations = ['20261228-230400-bzopes_g','20261228-232247-3u0uzfgo']
    if set(tests+confirmations) & set(data['training_runs']):
        raise ValueError('Training and test runs overlap')
    rows,_,_,groups = collect(tests+confirmations,seconds)
    if limit:
        rng = np.random.default_rng(seed)
        use = np.concatenate([rng.choice(idx,min(len(idx),limit),replace=False)
                              for g in np.unique(groups) if len(idx:=np.flatnonzero(groups==g))])
        rows, groups = rows[use], groups[use]
    pick = groups<len(tests)
    experiments = data['experiments']
    incumbent, source = data['incumbent'], data['source']
    baseline = {'incumbent':incumbent}
    if source['weights'] != incumbent['weights']:
        baseline['live'] = source
    results, samples = {}, {}
    print('Selection and confirmation',pick.sum(),(~pick).sum(),'seed',seed,flush=True)
    for label in [*baseline,*experiments]:
        if label in baseline:
            model = verified(baseline[label])
        else:
            model = transformed(source, experiments[label])
        values = trial(lib,model,rows,seconds,seed)
        values = scored(values.astype(np.float64),rows,seconds)
        if not np.isfinite(values).all():
            raise ValueError('Invalid numerical result')
        samples[label] = values
        results[label] = dict(weights=weights(model),selection=report(values[pick]),
                              confirmation=report(values[~pick]),combined=report(values),
                              intervals=paired(samples['incumbent'][pick],values[pick],groups[pick]))
        if label in experiments:
            results[label]['reward_parameters'] = describe(experiments[label]['reward'])
        print(label,np.round(values.mean(0),4),round(perf_counter()-started,1),flush=True)
        atomic_json(out/'progress.json',results)
        del model
    # Choose one finalist before checking the additional two recordings.
    winner = choose(results)
    for label in experiments:
        results[label]['versus_control'] = paired(samples['control'][pick],samples[label][pick],groups[pick])
    kept = winner if confirm(results['incumbent']['confirmation'],
                             results[winner]['confirmation']) else 'incumbent'
    # Live exhibition and long-term promotion are separate decisions. Try the
    # strongest newly trained actor while keeping the best supported archive.
    play = kept
    if data.get('arena_only') and kept == 'incumbent':
        play = exhibition(results,experiments)
    summary = dict(runs=tests,confirmation=confirmations,seed=seed,horizon=seconds,play=play,
                   selection_n=int(pick.sum()),confirmation_n=int((~pick).sum()),results=results,
                   winner=winner,kept=kept,seconds=perf_counter()-started)
    np.savez_compressed(out/'pairs.npz',**samples,group=groups,wave=rows[:,0])
    atomic_json(out/'scores.json',summary)
    if play in experiments:
        model = transformed(source,experiments[play])
        path = out/'offline.zip'
        model.save(path)
        row = dict(path=str(path),sha256=digest(path),weights=results[play]['weights'],
                   reward_parameters=results[play]['reward_parameters'])
    else:
        row = {k:baseline[kept][k] for k in ('path','sha256','weights')}
        row['reward_parameters'] = incumbent.get('reward_parameters') or describe(STANDARD)
    verified(row)
    if data.get('arena_only'):
        atomic_json(out/'play.json',dict(**row,winner=play,parent=data['parent'],
                    incumbent=incumbent['sha256'],scores=str(out/'scores.json')))
    if kept != play:
        row = {k:incumbent[k] for k in ('path','sha256','weights')}
        row['reward_parameters'] = incumbent.get('reward_parameters') or describe(STANDARD)
        verified(row)
    atomic_json(out/'best.json',dict(**row,winner=kept,parent=data['parent'],
                                    incumbent=incumbent['sha256'],scores=str(out/'scores.json')))
    print('Kept',kept,row['path'],flush=True)


def exhibition(results, experiments):
    anchor = results['incumbent']
    safe = [name for name in experiments if all(
        results[name][part]['survival'] >= anchor[part]['survival']-.01
        for part in ('selection','confirmation'))]
    # Fall back to the strongest short-term survivor if the entire grid is weaker.
    if not safe:
        return max(experiments,key=lambda k:results[k]['combined']['survival'])
    return max(safe,key=lambda k:results[k]['selection']['utility'])


def choose(results):
    best = 'incumbent'
    anchor = results[best]['selection']
    for name, result in results.items():
        if (eligible(anchor,result['selection'],result['intervals']['utility']) and
                result['selection']['utility']>results[best]['selection']['utility']):
            best = name
    return best


def confirm(base, candidate):
    return (candidate['utility']>=base['utility'] and
            candidate['survival']>=base['survival']-.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--best',type=Path,default=FIRST/'best.json')
    parser.add_argument('--parent')
    parser.add_argument('--arena-only',action='store_true')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--starts',type=int,default=12000)
    parser.add_argument('--generations',type=int,default=10)
    parser.add_argument('--limit',type=int,default=14,help='Snapshots per match, 0 for all')
    parser.add_argument('--seconds',type=int,default=10)
    args = parser.parse_args()
    if args.seconds<1 or args.limit<0:
        parser.error('Expected a positive duration and nonnegative snapshot limit')
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = args.seed
    if seed is None:
        seed = 783013 if not args.parent else 783013 + int(args.parent[9:15])
    data = fit(args.out,args.best,args.parent,seed,args.starts,args.generations,arena_only=args.arena_only)
    evaluate(args.out,data,limit=args.limit,seconds=args.seconds)


if __name__ == '__main__':
    main()
