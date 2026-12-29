"""Train one offline Bull challenger from a completed live branch. No live writes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from brotato_ai.training.checkpoints import load_temporal_checkpoint
from tools.launch.bull_continuous import (HZ, LIVE, METRICS, actor_columns, basis, collect, distill,
                                         load, save_model, training_runs)
from v4.practice.runtime import digest, weights, atomic_json
from v4.live_storage import require_arena_space

ARENA = Path('models/arena/continuous-10m')
WAVES = (7, 8, 9)
MATERIAL_RATE = {7: 4., 8: 2.5, 9: 8.}


STANDARD = (1., .35, .75)


def utility(measures, wave, seconds, reward=STANDARD):
    """Keep the survival and uptime terms; value spare HP less than collected income."""
    _, alive, hp, _, _, _, kills, wallet, uptime, _, hp0 = np.moveaxis(measures, -1, 0)
    survival, health, income = reward
    universal = survival*alive + .4*uptime/seconds + health*(hp-hp0)/50
    character = (income*wallet+(1-income)*kills)/(seconds*MATERIAL_RATE[wave])
    return .50*universal + .40*character


def train_one(lib, model, pool, out, seed, starts, generations, *,reference=None,extra_metrics=(),
              reward=STANDARD, teacher=None, save=True, wave_ids=WAVES,
              objective=utility, projection=None, callback=None, workers=1, seen_cells=None,
              partitions=1):
    prior, proxy = teacher if teacher is not None else distill(lib, pool, model)
    projection = basis() if projection is None else projection
    theta = np.zeros(len(projection))
    m, v = theta.copy(), theta.copy()
    random = np.random.default_rng(seed)
    pairs = 20
    batch, rem = divmod(starts, 2*pairs*generations)
    if rem or batch<1 or starts>2**24:
        raise ValueError('Require a positive multiple of 40 times generations, up to 2^24')
    if partitions<1 or batch%partitions:
        raise ValueError('Rollout partitions must divide the batch')
    block=batch//partitions
    cells = np.empty(starts, np.uint32)
    waves = {w:pool[pool[:, 0]==w] for w in wave_ids}
    if any(not len(x) for x in waves.values()):
        raise ValueError('Missing training wave')
    start = perf_counter()
    simulated = 0.
    # CDLL releases the GIL. Each native call has a private World and RNG,
    # disjoint cells and one metrics row. Reduce in index order after joining.
    threads=ThreadPoolExecutor(max_workers=workers) if workers>1 else nullcontext()
    with threads as executor, (out/'progress.jsonl').open('x') as log:
        for g in range(generations):
            frac = g / generations
            seconds = 5 if frac<.8 else 10
            directions = random.normal(size=(pairs, len(theta)))
            noise = np.vstack((directions, -directions))
            params = theta + (.19-.13*frac)*noise
            coefficients = np.ascontiguousarray(prior + np.einsum('ij,jkl->ikl', params, projection), np.float32)
            blocks=np.empty((len(params),partitions,getattr(lib,'metric_width',len(METRICS))))
            utility_values = np.empty(len(params))
            # Small blocks let idle workers help finish the crowded waves.
            # Launch later waves first and keep the original ordering for the
            # random draws, cell permutation, pair gaps and reductions.
            assignments=[wave_ids[(j%pairs+g)%len(wave_ids)] for j in range(len(params))]
            order=sorted(range(len(params)),key=assignments.__getitem__,reverse=True)
            def rollout(task):
                j,part=task
                wave=assignments[j]
                rows = waves[wave]
                first=(g*len(params)+j)*batch+part*block
                lib.rollout(rows,len(rows),first,block,seed,HZ*seconds,coefficients[j],
                            blocks[j,part],cells[first:first+block])
            dispatch=executor.map if executor else map
            list(dispatch(rollout,((j,p) for j in order for p in range(partitions))))
            measurements=blocks.mean(axis=1)
            for j,wave in enumerate(assignments):
                utility_values[j]=objective(measurements[j],wave,seconds,reward)
            simulated += measurements[:,8].sum()*batch
            gaps = utility_values[:pairs]-utility_values[pairs:]
            grad = (directions.T@gaps)/(pairs*max(1e-7,np.sqrt(np.mean(gaps**2))))
            m, v = .9*m+.1*grad, .99*v+.01*grad**2
            step = (.067-.045*frac)*(m/(1-.9**(g+1)))/(np.sqrt(v/(1-.99**(g+1)))+1e-6)
            theta = np.clip(theta+step,-2.5,2.5)
            report = dict(generation=g+1, starts=(g+1)*len(params)*batch, horizon=seconds, reward=reward,
                          elapsed_s=round(perf_counter()-start,2), utility=utility_values.mean(),
                          survival=measurements[:,1].mean(), wallet=measurements[:,7].mean(),
                          kills=measurements[:,6].mean(), hp=measurements[:,2].mean())
            if measurements.shape[1]>len(METRICS):
                report['damage_ratio']=measurements[:,11].mean()
            if reference is not None:
                # Rescore the same training rollouts on one scale. No new
                # starts, validation pass or feedback into the optimizer.
                report['common_score']=float(np.mean([
                    reference(measurements[j],wave,seconds) for j,wave in enumerate(assignments)]))
                report.update({k:float(measurements[:,i].mean()) for i,k in enumerate(extra_metrics,12)
                               if i<measurements.shape[1]})
            if callback:
                callback(report,measurements[:,9].mean())
            print(json.dumps(report),file=log,flush=True)
            if (g+1)%5==0 or g==0:
                print(report,flush=True)
    if seen_cells is None:
        unique=int(np.count_nonzero(np.bincount(cells)))
    else:
        previous=np.count_nonzero(seen_cells)
        seen_cells[cells]=True
        unique=int(np.count_nonzero(seen_cells)-previous)
    if unique!=starts:
        raise ValueError('Duplicate player cells')
    delta = np.einsum('j,jkl->kl',theta,projection)
    if save:
        save_model(model,delta,out/'offline.zip',columns=actor_columns(lib))
    return dict(reward=reward,distillation=proxy,unique=unique,simulated_seconds=simulated,theta=theta.tolist(),
                seed=seed,workers=workers,partitions=partitions,training_seconds=perf_counter()-start)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.umask(0o077)
    start = perf_counter()
    parent = LIVE/args.parent
    check = json.loads((parent/'integrity.json').read_text())
    trial = check['arena_trial']
    game = json.loads((parent/'verified-game.json').read_text())
    if (game['character']!='character_bull' or game['danger']!=5 or not trial['reload']
            or trial['updates']!=check['updates'] or not check['reload']):
        raise ValueError('Expected a verified Bull trial')
    out = args.out
    require_arena_space(out)
    out.mkdir(parents=True,exist_ok=False)
    source = parent/'arena_final.zip'
    model = load_temporal_checkpoint(source, device='cpu')
    if weights(model)!=trial['final']:
        raise ValueError('Unverified live weights')
    runs = training_runs()
    # The previous six test runs and the next untouched run stay outside training.
    if game['wave']>=7:
        runs.append(parent.name)
    pool=collect(runs)[0]
    print('Loaded',len(pool),'frames and',game['updates'],'live PPO updates',flush=True)
    report=train_one(load(ARENA/'continuous.so'), model, pool, out, args.seed,
                     args.starts,args.generations)
    reloaded=load_temporal_checkpoint(out/'offline.zip',device='cpu')
    if weights(reloaded)!=weights(model) or weights(reloaded)==trial['final']:
        raise ValueError('Candidate reload mismatch')
    report.update(parent=parent.name, training_runs=runs, seed=args.seed, generations=args.generations,
                  source=str(source),initial=trial['final'], final=weights(reloaded),
                  sha256=digest(out/'offline.zip'), wall_seconds=perf_counter()-start)
    atomic_json(out/'training.json', report)
    print('Offline challenger verified',report['unique'],report['wall_seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--starts',type=int,default=1_000_000)
    parser.add_argument('--generations',type=int,default=50)
    parser.add_argument('--seed',type=int,default=913953)
    run(parser.parse_args())
