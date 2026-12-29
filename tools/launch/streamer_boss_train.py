"""A timed, training-only Streamer session starting directly at wave 20."""
import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
from random import Random
import time

import numpy as np

from tools.launch.streamer_arena import (ESCAPE_SWAPS, LINK_SWAPS, OBJECTIVE, arrival_rate,
                                        collect, load_candidate, sim)
from tools.launch.streamer_campaign import duration, read_route, recorded_starts
from tools.launch.streamer_campaign_train import (CONTEXT, LOSS_SOURCES, STATS, SWAPS, campaign_basis,
                                                 combat_rates, simulate)
from tools.launch.streamer_parallel import worker_pool
from tools.launch.streamer_progression import EXTRA, Loadout, events
from tools.launch.streamer_shop import BASE, RUNS, games
from v4.live_storage import require_arena_space
from v4.practice.runtime import append_json, atomic_json, digest, weights


BLOCK = 4*len(SWAPS)


def final_build(name):
    start = recorded_starts(name, only=20)[20]
    shop = list(events(RUNS/name/'match-001', 'shop'))
    order = next(r for r in shop if r['wave']['number']==19 and r['selected_role']=='next_wave')
    level = sum(r['selected_role']=='upgrade_choice' for r in shop)
    build = Loadout(start.cash,start.bank,start.stats,start.weapons,level=level,upgrades=level)
    for item in order['build']['items']:
        key = item['id']
        build.items[key] += 1
        if key.startswith('item_turret') and key!='item_turret_healing':
            build.stats['damage_turrets'] += 1
        for e in item.get('effects',()):
            # The exit stats include the stat_* entries. The recorded start
            # already accounts for pickup, speed reduction and piercing.
            if e['key'] in EXTRA-{'remove_speed'} and not e.get('custom_key') and not e.get('stat_scaled'):
                build.stats[e['key']] += e['value']
    return build


class FinalPool:
    def __init__(self,names):
        self.builds = [final_build(name) for name in names]
        self.bosses = [read_route(name,only=20).bosses[20] for name in names]
        if not self.builds or any(len(pair)!=2 for pair in self.bosses):
            raise ValueError('Expected two recorded bosses per wave-20 opening')
        # The recordings end on death. Continue spawning through 90 s with
        # the arena's wave-20 rates, including the unobserved final seconds.
        self.table = np.empty((duration(20)*sim.HZ,2),np.float32)
        self.table[:,1] = -1
        for t in range(0,duration(20),10):
            self.table[t*sim.HZ:(t+10)*sim.HZ,0] = arrival_rate(20,False,duration(20)-t,10)/sim.HZ

    def route(self,rng):
        return {20:rng.choice(self.bosses)}, ()

    def spawns(self,wave,horde,rng):
        if wave!=20 or horde:
            raise ValueError('Only wave 20 boss fights are enabled')
        return self.table

    def batch(self,n,seed):
        # Both signs of a perturbation see each recorded build equally.
        if n%len(self.builds):
            raise ValueError('Unbalanced final-wave batch')
        builds = self.builds*(n//len(self.builds))
        Random(seed).shuffle(builds)
        return builds


def metrics(data):
    row = dict(zip(STATS,data.tolist(),strict=True))
    n = int(row['entered'])
    clear, finish = int(row['cleared']), int(row['boss_finishes'])
    if not 0<=finish<=clear<=n or any(row[k] for k in ('buys','paid','rerolls','upgrades')):
        raise ArithmeticError('Unexpected boss or shop totals')
    return dict(episodes=n,clears=clear,boss_finishes=finish,timer_clears=clear-finish,
                clear_rate=clear/n,mean_seconds=row['seconds']/n,mean_kills=row['kills']/n,
                mean_bosses_left=row['bosses_left']/n,**combat_rates([row]))


def restore_counts(row):
    """Recover just the reported sufficient statistics from a saved update."""
    n,seconds,checks = row['episodes'],row['seconds'],row['checks']
    counts = dict(entered=n,cleared=row['clears'],boss_finishes=row['boss_finishes'],
                  seconds=seconds,kills=round(row['mean_kills']*n),
                  bosses_left=round(row['mean_bosses_left']*n),damage_hits=row['hits'],
                  exit_checks=checks,contact_ticks=round(row['contact_fraction']*seconds*sim.HZ),
                  hp_lost=row['hp_lost_per_minute']*seconds/60)
    for source in ('body','ranged'):
        counts[source+'_hits']=round(row[source+'_hits_per_minute']*seconds/60)
    for source in LOSS_SOURCES:
        counts['hp_lost_'+source]=row['hp_lost_per_minute_by_source'][source]*seconds/60
    for key,fraction in zip(('closed_050','closed_100','closed_150'),row['closed_fraction'],strict=True):
        counts[key]=round(fraction*checks)
    return np.array([counts.get(key,0.) for key in STATS],dtype=float)


def resume_fit(out,state,rng,pairs,batch,width):
    """Continue at an update boundary, including any incomplete swap block."""
    g=state['updates']
    recent=deque(maxlen=BLOCK)
    if state['phase']!='fit' or state['episodes']!=g*2*pairs*batch or g<1:
        raise ValueError('Expected a paused fit')
    with (out/'training.jsonl').open() as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            if (r['update']!=i+1 or r['wave']!=20 or r['profile']!=i%len(SWAPS)+1
                    or r['episodes']!=2*pairs*batch):
                raise ValueError('Inconsistent training history')
            recent.append(r)
            # Reproduce the two coordinator draws only. No fights are replayed.
            rng.integers(0,2**32,size=pairs)
            rng.standard_normal((pairs,width))
    blocks=out/'blocks.jsonl'
    complete=list(map(json.loads,blocks.read_bytes().splitlines())) if blocks.exists() else []
    if (not recent or recent[-1]['update']!=g or recent[-1]['theta']!=state['theta']
            or len(complete)!=g//BLOCK or (complete and complete[-1]!=state['last_block'])
            or (complete and max(complete,key=lambda b:b['score'])!=state['best_block'])
            or json.loads((out/'progress.json').read_bytes())!=state):
        raise ValueError('Trainer still running or journals do not match the saved update')
    partial=[r for r in recent if r['update']>g-g%BLOCK]
    block=sum((restore_counts(r) for r in partial),np.zeros(len(STATS)))
    return restore_counts(state),block,[r['score'] for r in partial]


def boss_basis():
    basis = campaign_basis(focus=True)
    # Give the visible warning the same probe scale as the specialist fit.
    basis[10:12] *= 8
    return basis


def checkpoint(out,source,theta,basis,updates):
    model = load_candidate(source)
    delta = np.einsum('j,jkl->kl',theta,basis)
    if np.any(delta[:,[0,5,*range(6,15),27,28,32,33,34]]):
        raise ArithmeticError('Expected a movement-only update')
    sim.apply_delta(model,delta[:,:32],columns=sim.STREAMER_COLS)
    path = out/'wave20.zip'
    model.save(path)
    choice = dict(path=str(path),sha256=digest(path),weights=weights(model),
                  trained_from=source['path'],training_waves=[20],updates=updates,
                  objective=OBJECTIVE,mode='wave20_only')
    load_candidate(choice)
    atomic_json(out/'training-choice.json',choice)
    return choice


def train(args,out,session,state):
    import torch
    torch.set_num_threads(1)
    source = json.loads(args.source.read_bytes())
    saved = json.loads((out/'run.json').read_bytes()) if args.resume else None
    if saved is not None:
        if saved['arena']!=digest(out/'continuous.so') or saved['source']!=source:
            raise ValueError('Changed arena or starting model')
        names=saved['training_games']
    else:
        names=[n for n in games() if json.loads((RUNS/n/'verified-game.json').read_bytes())['wave']==20]
    pool = FinalPool(names)
    batch = len(names)*max(1,16//len(names))
    lib = sim.load(out/'continuous.so') if args.resume else sim.build(out,streamer=True)
    model = load_candidate(source)
    rows = collect(names,5,only_wave=20)[0]
    if not len(rows) or not np.all(rows[:,0]==20):
        raise ArithmeticError('Compact actor fit requires wave 20 only')
    prior,fit = sim.distill(lib,rows,model,separate_paths=True,context=CONTEXT)
    basis = boss_basis()
    pairs = 12
    manifest = dict(mode='wave20_only',training_waves=[20],source=source,seed=args.seed,
                    wall_seconds=args.seconds,workers=args.workers,pairs=pairs,batch=batch,
                    training_games=names,distill_rows=len(rows),fit=fit,objective=OBJECTIVE,
                    rewards=SWAPS,links=LINK_SWAPS,escape=ESCAPE_SWAPS,shop_training=False,
                    test_episodes=0,arena=digest(out/'continuous.so'),parent=session.name,
                    builds=[dict(hp=b.stats['max_hp'],armor=b.stats['armor'],cash=b.cash,
                                 bank=b.bank,weapons=b.weapons,level=b.level) for b in pool.builds],
                    boss_pairs=pool.bosses)
    if saved is None:
        atomic_json(out/'run.json',manifest)
    elif saved!=json.loads(json.dumps(dict(manifest,workers=saved['workers']))):
        raise ValueError('Incompatible wave 20 fit or training parameters')

    def worker(job):
        # Keep the fixed arena, builds and distilled actor local. Each job
        # carries the current coefficients explicitly across the fork.
        seed,k,coeff = job
        delta = np.einsum('j,jkl->kl',coeff,basis)
        score,common,values = simulate(lib,pool,(),seed,prior+delta,SWAPS[k],LINK_SWAPS[k],
                                       ESCAPE_SWAPS[k],final_builds=pool.batch(batch,seed))
        if np.any(values[:19]) or values[19,0]!=batch:
            raise ArithmeticError('Expected every episode to start and finish in wave 20')
        return score,common,values[19].copy()

    with worker_pool(worker,args.workers) as run:
        fit_updates(args,out,state,source,basis,pairs,batch,run)


def fit_updates(args,out,state,source,basis,pairs,batch,run):
    rng = np.random.default_rng(args.seed)
    g = state['updates']
    if args.resume:
        total,block,block_scores=resume_fit(out,state,rng,pairs,batch,len(basis))
        # Account for handover time inside the original wall-clock budget.
        pause=max(0.,time.time()-(out/'progress.json').stat().st_mtime)
        started=time.monotonic()-state['elapsed']-pause
        theta=np.array(state['theta'])
        best_theta=np.array(state['best_theta'])
    else:
        total=np.zeros(len(STATS))
        block=np.zeros_like(total)
        block_scores=[]
        started=time.monotonic()
        theta=np.zeros(len(basis))
        best_theta=theta.copy()
    best_score=state.get('best_block',{}).get('score',-np.inf)
    best_update=state.get('best_block',{}).get('update',0)
    recent=deque([(time.monotonic()-started,state['episodes'])])
    append_json(out/'workers.jsonl',dict(time=time.time(),start_update=g,workers=args.workers,
                episodes=state['episodes'],elapsed=state['elapsed'],resume=args.resume,
                nice=os.getpriority(os.PRIO_PROCESS,0),scheduling=os.sched_getscheduler(0)))
    print('Wave 20 only at update',g,'with',args.workers,'persistent workers',flush=True)
    while time.monotonic()-started < args.seconds or g==0:
        if (RUNS/'stop.request').exists() or (BASE/'verified-clear.json').exists():
            state['phase']='stopped'
            break
        k = g%len(SWAPS)
        fraction = min(1.,(time.monotonic()-started)/args.seconds)
        sigma = .025*(1-.7*fraction)
        step = .012*(1-.9*fraction)
        seeds = rng.integers(0,2**32,size=pairs).tolist()
        noise = rng.standard_normal((pairs,len(theta)))
        jobs = [(seeds[j],k,theta+sign*sigma*noise[j]) for j in range(pairs) for sign in (1,-1)]
        results = list(run(jobs))
        scores = np.array([r[0] for r in results]).reshape(-1,2)
        common = float(np.mean([r[1] for r in results]))
        wave_data = sum(r[2] for r in results)
        if wave_data[0]!=2*pairs*batch or not np.isfinite(scores).all():
            raise ArithmeticError('Expected every episode to start and finish in wave 20')
        grad = (scores[:,0]-scores[:,1])@noise/pairs
        theta = np.clip(theta+step*grad/max(1e-10,np.linalg.norm(grad)),-.08,.08)
        total += wave_data
        block += wave_data
        block_scores.append(common)
        g += 1
        elapsed = time.monotonic()-started
        current = metrics(wave_data)
        append_json(out/'training.jsonl',dict(update=g,wave=20,profile=k+1,elapsed=elapsed,
                    score=common,objective=float(scores.mean()),theta=theta.tolist(),**current))
        # Compare only complete blocks with identical swap counts. Keep the
        # best training block's final update separately from the newest one.
        if g%BLOCK==0:
            score = float(np.mean(block_scores))
            summary = dict(update=g,score=score,**metrics(block))
            if g==BLOCK:
                state['first_block']=summary
            state['last_block']=summary
            if score>best_score:
                best_score,best_theta,best_update = score,theta.copy(),g
                state['best_block']=summary
            append_json(out/'blocks.jsonl',summary)
            block.fill(0)
            block_scores.clear()
        recent.append((elapsed,int(total[0])))
        while elapsed-recent[1][0]>=30:
            recent.popleft()
        span=elapsed-recent[0][0]
        state.update(metrics(total),phase='fit',updates=g,elapsed=elapsed,progress=min(1.,elapsed/args.seconds),
                     profile=k+1,completed=min(g,len(SWAPS)),current=current,workers=args.workers,
                     starts_per_s=(total[0]-recent[0][1])/span,speed_window_s=span,
                     mean_starts_per_s=total[0]/elapsed,theta=theta.tolist(),best_theta=best_theta.tolist())
        atomic_json(out/'progress.json',state)
        if g==1 or g%100==0:
            print(g,'updates',state['episodes'],'wave 20 starts, clears',state['clears'],
                  'both bosses',state['boss_finishes'],round(elapsed,1),'s',flush=True)
    if g:
        state['checkpoint']=checkpoint(out,source,best_theta if best_update else theta,basis,best_update or g)
    if state['phase']!='stopped':
        state.update(phase='ready',progress=1.)
    atomic_json(out/'progress.json',state)
    print(state['phase'],state['episodes'],'wave 20 starts',flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('session')
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--seconds',type=int,default=3600)
    cli.add_argument('--workers',type=int,help='Persistent rollout workers, up to 12 by default after a match')
    cli.add_argument('--seed',type=int,default=719020)
    cli.add_argument('--resume',action='store_true',help='Continue a paused wave 20 fit at the saved update')
    args = cli.parse_args()
    if args.workers is None:
        limit=12 if (RUNS/args.session/'verified-game.json').is_file() else 4
        args.workers=min(limit,len(os.sched_getaffinity(0)))
    if min(args.seconds,args.workers)<1 or args.workers>24 or args.session!=(RUNS/'current').read_text().strip():
        cli.error('Expected a positive duration and 1 to 24 workers for the current session')
    os.umask(0o077)
    session = RUNS/args.session
    cfg = json.loads((session/'config.json').read_bytes())
    if cfg['character']!='character_streamer' or cfg['danger']!=5:
        raise ValueError('Expected Danger 5 Streamer')
    out = BASE/args.session/'wave20'
    require_arena_space(out)
    if not args.resume:
        out.mkdir(parents=True,exist_ok=False)
    with (out/'trainer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.resume:
            state=json.loads((out/'progress.json').read_bytes())
        else:
            state = dict(character=cfg['character'],mode='wave20_only',training_waves=[20],waves='20',
                         seconds_budget=args.seconds,phase='prepare',progress=0.,profiles=len(SWAPS),
                         episodes=0,completed=0,tested=0,elapsed=0.,updates=0,started_at=time.time())
            atomic_json(out/'progress.json',state)
        initial=state['updates']
        try:
            train(args,out,session,state)
        except BaseException:
            if not args.resume or state['updates']!=initial:
                state['phase']='fallback'
                atomic_json(out/'progress.json',state)
            raise


if __name__=='__main__':
    main()
