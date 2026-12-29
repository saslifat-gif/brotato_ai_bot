"""Paired closed-loop validation of two saved Bull PPO policies on held-out matches."""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from stable_baselines3 import PPO
import torch

from tools.launch.bull_continuous import (HZ, METRICS, PREVIOUS, collect,
                                         initialize, live_training, load, observe, policy_eval, replay, results)


def trial(lib, model, rows, horizon, seed, *, pause=None):
    if pause is None:
        pause = .02 if live_training() else 0.
    worlds = initialize(lib, rows, seed)
    random = np.random.default_rng(seed)
    for _ in range(horizon*HZ):
        obs = observe(lib, worlds)
        logits = policy_eval(model, obs)
        # Gumbel-max sampling shares all nine action variates across models.
        actions = (logits + random.gumbel(size=logits.shape)).argmax(1).astype(np.int32)
        lib.step_batch(worlds, len(rows), actions)
        if pause:
            sleep(pause)
    return results(lib, worlds, horizon*HZ)


def compare(before, after):
    a, b = before.mean(0), after.mean(0)
    return {key: dict(previous=float(x), trained=float(y), delta=float(y-x))
            for key, x, y in zip(METRICS, a, b)}


def bootstrap(before, after, group):
    # Resample whole matches to preserve within-match and overlap dependence.
    labels = np.unique(group)
    sums = np.stack([(after[group==i]-before[group==i]).sum(0) for i in labels])
    counts = np.array([(group==i).sum() for i in labels])
    draw = np.random.default_rng(7041).integers(len(labels), size=(10000, len(labels)))
    samples = sums[draw].sum(1)/counts[draw].sum(1)[:, None]
    bounds = np.quantile(samples, [.025, .975], axis=0).T
    return {key: v.tolist() for key, v in zip(METRICS, bounds)}


def run(out, runs, horizon, repeats, seed, threads):
    torch.set_num_threads(threads)
    summary = json.loads((out/'training.json').read_text())
    if len(set(runs)) != len(runs) or set(runs).intersection(summary['runs']):
        raise ValueError('Use distinct held-out runs')
    lib = load(out/'continuous.so')
    start = perf_counter()
    data = collect(runs, horizon)
    rows, _, _, group = data
    report = dict(runs=runs, horizon=horizon, repeats=repeats, seed=seed,
                  starts=len(rows), paired_episodes=len(rows)*repeats, calibration=replay(lib, data))
    print(json.dumps(report), flush=True)
    values = []
    for label, path in [('previous', PREVIOUS), ('trained', out/'bull.zip')]:
        model = PPO.load(path, device='cpu')
        trials = []
        for i in range(repeats):
            results_i = trial(lib, model, rows, horizon, seed+i)
            trials.append(results_i)
            print(label, i+1, np.round(results_i.mean(0),3), round(perf_counter()-start,1), flush=True)
        values.append(np.array(trials))
    a, b = [v.mean(0, dtype=np.float64) for v in values]
    report['metrics'] = compare(a, b)
    report['delta_run_bootstrap_95'] = bootstrap(a, b, group)
    for field, labels in [('match', np.array(runs)[group]), ('wave', rows[:, 0].astype(int))]:
        report[field] = {str(k): dict(n=int((labels==k).sum()), metrics=compare(a[labels==k], b[labels==k]))
                         for k in np.unique(labels)}
    report['wall_s'] = perf_counter()-start
    np.savez_compressed(out/f'paired-{horizon}s.npz', previous=values[0], trained=values[1],
                        group=group, wave=rows[:, 0], names=METRICS)
    (out/f'evaluation-{horizon}s.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['metrics']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--horizon', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--seed', type=int, default=98341)
    parser.add_argument('--threads', type=int, default=1 if live_training() else 3)
    args = parser.parse_args()
    run(args.out, [p.name for p in args.runs], args.horizon, args.repeats, args.seed, args.threads)


if __name__ == '__main__':
    main()
