"""Five-minute numerical training window followed by a fixed Bull model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.launch.bull_alternate import ROOT, BASE, RUNS, FIRST, read_best
from v4.practice.runtime import atomic_json

BANK = BASE/'arena-only'
# The first intermission spent 158 s on 40 generations per profile and
# 84 s loading, testing and saving. 54 generations targets 297 s total.
GENERATIONS = 54
STARTS = 6000 * GENERATIONS
FIT_SHARE = .72
LIMIT = 390
NAMES = ['control'] + [f'swap{i}' for i in range(1,9)]


def progress(out, elapsed, starts=STARTS):
    completed = episodes = 0
    state = dict(phase='prepare',elapsed=elapsed,tested=0,progress=0.)
    for i,name in enumerate(NAMES):
        folder = out/name
        if (folder/'training.json').exists():
            completed += 1
            episodes += starts
            continue
        if (folder/'progress.jsonl').exists():
            try:
                last = (folder/'progress.jsonl').read_text().splitlines()[-1]
                row = json.loads(last)
                episodes += min(starts, row['starts'])
                state.update(phase='fit', index=i+1, reward=row['reward'],
                             horizon=row['horizon'],generation=row['generation'],**metrics(row))
            except (OSError,KeyError,ValueError,IndexError):
                pass
        break
    state.update(episodes=episodes,completed=completed,progress=FIT_SHARE*episodes/(9*starts))
    if completed == 9:
        stats = json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else {}
        state.update(phase='test',tested=len(stats),progress=FIT_SHARE+(.98-FIT_SHARE)*len(stats)/10)
        if stats:
            front = max(stats.values(), key=lambda row: row['selection']['utility'])
            state.update(metrics(front['selection']))
            state['relative']=state['utility']/stats['incumbent']['selection']['utility']-1
    return state


def metrics(record):
    return {k: record[k] for k in ('survival','wallet','kills','hp','utility')}


def checked(session):
    if (RUNS/'stop.request').exists():
        return False
    if any((RUNS/k).read_text().strip()!=session.name for k in ('current','verified')):
        raise RuntimeError('Bull game changed during training')
    return True


def run_window(session, best, out):
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',PYTHONPATH='src:.')
    args = ['chrt','-i','0',sys.executable,'-u','-m','tools.launch.bull_reward_sweep',
            '--arena-only','--parent',session.name,'--best',str(best.relative_to(ROOT)),
            '--out',str(out.relative_to(ROOT)),'--starts',str(STARTS),
            '--generations',str(GENERATIONS),'--limit','0']
    start=time.monotonic()
    marker=session/'arena-progress.json'
    atomic_json(marker,progress(out,0))
    with (BANK/(session.name+'.log')).open('a') as log:
        child=subprocess.Popen(args,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                elapsed=time.monotonic()-start
                if not checked(session) or elapsed>LIMIT:
                    return False
                display=progress(out,elapsed)
                if display['phase']=='prepare' and display['completed']>0:
                    # Leave the last completed batch visible while opening a new log.
                    display=json.loads(marker.read_text())
                    display['elapsed']=elapsed
                atomic_json(marker,display)
                time.sleep(1)
            return child.returncode==0
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def between_matches(session):
    if not checked(session):
        return
    BANK.mkdir(exist_ok=True)
    best=BANK/'best.json'
    if not best.exists():
        previous=BASE/'rewards-01/best.json'
        atomic_json(best,read_best(previous if previous.exists() else FIRST/'best.json'))
    chosen=read_best(best)
    out=BANK/session.name
    marker=session/'arena-progress.json'
    started=time.monotonic()
    print('Starting Bull offline training',session.name,flush=True)
    finished=(out/'best.json').exists() or run_window(session,best,out)
    if not checked(session):
        return
    if finished:
        next_best=read_best(out/'best.json')
        record=json.loads((out/'training.json').read_text())
        if (not record['arena_only'] or next_best['parent']!=session.name or
                record['source']['sha256']!=next_best['incumbent'] or
                chosen['sha256'] not in (next_best['incumbent'],next_best['sha256'])):
            raise RuntimeError('Unexpected arena checkpoint chain')
        chosen=read_best(out/'play.json')
        if (chosen['incumbent']!=next_best['incumbent'] or chosen['parent']!=session.name or
                Path(chosen['path']).resolve()!=(out/'offline.zip').resolve()):
            raise RuntimeError('Expected this round’s frozen arena player')
        atomic_json(best,next_best)
    status=progress(out,time.monotonic()-started)
    if finished:
        scores=json.loads((out/'scores.json').read_text())
        status.update(phase='ready',progress=1.,**metrics(scores['results'][chosen['winner']]['combined']))
        status['relative']=status['utility']/scores['results']['incumbent']['combined']['utility']-1
    else:
        status.update(phase='fallback')
    atomic_json(marker,status)
    print('Next fixed Bull model',chosen['path'],status,flush=True)
    time.sleep(5)
    if checked(session):
        atomic_json(RUNS/'bull-arena-once.json',dict(parent=session.name,mode='arena_only',
                    checkpoint=chosen['path'],sha256=chosen['sha256'],
                    reward_parameters=chosen.get('reward_parameters')))
