"""Bull-only checkpoint handoff at a verified match boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys

from v4.practice.runtime import atomic_json, digest

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'models/live-linux'
BASE = ROOT/'models/arena'
BANK = BASE/'alternating'
FIRST = BASE/'alternate-01'


def read_best(path):
    row = json.loads(path.read_text())
    candidate = (ROOT/row['path']).resolve(strict=True)
    if not (candidate.is_relative_to(BASE) or
            (candidate.parent.parent == RUNS and candidate.name == 'arena_final.zip')):
        raise RuntimeError('Invalid Bull candidate location')
    if digest(candidate) != row['sha256']:
        raise RuntimeError('Bull checkpoint mismatch')
    return row


def offline(session, best):
    out = BANK/session.name
    if not (out/'best.json').exists():
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', PYTHONPATH='src:.')
        cmd = ['chrt', '-i', '0', sys.executable, '-u', '-m', 'tools.launch.bull_reward_sweep',
               '--parent', session.name, '--best', str(best.relative_to(ROOT)),
               '--out', str(out.relative_to(ROOT))]
        try:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, timeout=120)
        except (subprocess.SubprocessError, OSError) as exc:
            print('Incomplete Bull reward sweep, keeping last tested model', exc, flush=True)
            return
    result = read_best(out/'best.json')
    if result['incumbent'] != read_best(best)['sha256'] or result['parent'] != session.name:
        raise RuntimeError('Stale Bull reward comparison')
    atomic_json(best, result)


def between_matches(session):
    BANK.mkdir(exist_ok=True)
    best = BANK/'best.json'
    if not best.exists():
        initial = read_best(FIRST/'best.json')
        initial['reward_parameters'] = dict(survival=1., hp=.35, materials=.75, kills=.25)
        atomic_json(best, initial)
    first_sweep = BASE/'rewards-01/best.json'
    if first_sweep.exists():
        result = read_best(first_sweep)
        if result['incumbent'] == read_best(best)['sha256'] and result['winner'] != 'incumbent':
            atomic_json(best, result)
    if (RUNS/'stop.request').exists():
        return
    if json.loads((session/'integrity.json').read_text()).get('arena_trial'):
        offline(session, best)
    if (RUNS/'stop.request').exists():
        return
    chosen = read_best(best)
    if any((RUNS/k).read_text().strip() != session.name for k in ('verified','current')):
        raise RuntimeError('Changed match before handoff')
    atomic_json(RUNS/'bull-arena-once.json',dict(parent=session.name, mode='alternate',
                checkpoint=chosen['path'], sha256=chosen['sha256'],
                reward_parameters=chosen.get('reward_parameters')))
    print('Next Bull model',chosen['path'],flush=True)
