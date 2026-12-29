"""Stream randomized Bull encounters into a linear action-head update."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO

from tools.launch.bull_arena import samples, simulate, features
from v4.combat_base import RICH_MAX_ENEMIES
from v4.live_storage import require_arena_space

# Raw observations follow nine legacy logits in the existing actor.
SLOTS = [(32, 5), (32 + 8 * RICH_MAX_ENEMIES, 3)]
COLS = [0, 1, 2, 3, 4] + [start + 8*i + j for start, count in SLOTS
                            for i in range(count) for j in range(4)]


def pack(rows):
    p = torch.tensor([r[1] for r in rows], dtype=torch.float32)
    a = torch.zeros(len(rows), max(5, max(len(r[2]) for r in rows)), 7)
    for i, row in enumerate(rows):
        a[i, :len(row[2])] = torch.tensor(row[2])
    return p, a


def generate(pool, n):
    players, actors = pool
    ix = torch.randint(len(players), (n,))
    p, a = players[ix], actors[ix]
    active = a[..., 4] > 0
    offset = a[..., :2] - p[:, None, :2]
    # Relocate within the arena. Keep builds, group sizes and measured speeds.
    lo = torch.tensor([24., 36.])
    hi = p[:, 4:6] - torch.tensor([24., 12.])
    p[:, :2] = (p[:, :2] + 170*torch.randn(n, 2)).clamp(lo, hi)
    p[:, 2:4] *= torch.randint(2, (n, 2))*2-1
    p[:, 7] = (p[:, 7] + .08*torch.randn(n)).clamp(.01, 1)
    # Rotate whole packs and individual trajectories, preserving approach angles.
    angle = 6.2831853*torch.rand(n, 1) + .65*torch.randn(active.shape)
    c, s = angle.cos(), angle.sin()
    def rotate(v):
        x, y = v.unbind(-1)
        return torch.stack((x*c-y*s, x*s+y*c), -1)
    delta = rotate(offset) * (.75 + .55*torch.rand(*active.shape, 1))
    pos = p[:, None, :2] + delta
    size = p[:, None, 4:6]
    folded = pos.remainder(2*size)
    a[..., :2] = torch.minimum(folded, 2*size-folded)
    a[..., 2:4] = rotate(a[..., 2:4]) * torch.where(folded > size, -1., 1.)
    a[~active] = 0
    return p, a


def encode(p, a):
    delta = a[..., :2] - p[:, None, :2]
    dist = delta.square().sum(-1)
    data = torch.cat((delta/p[:, None, 4:6], a[..., 2:4]/1000), -1)
    parts = [p[:, :2]*2/p[:, 4:6]-1, p[:, 2:4]/1000, p[:, 7:8]]
    for enemy, (_, k) in zip((1, 0), SLOTS):
        valid = (a[..., 4]>0) & (a[..., 6]==enemy)
        order = dist.masked_fill(~valid, torch.inf).argsort(stable=True, dim=1)[:, :k]
        values = data.gather(1, order[..., None].expand(-1, -1, 4))
        parts.append((values * valid.gather(1, order)[..., None]).flatten(1))
    return torch.cat(parts, 1).clamp(-1, 1)


def summary(p, a):
    distances = (a[..., :2]-p[:, None, :2]).square().sum(-1).sqrt()
    nearest = distances.masked_fill(a[..., 4]==0, torch.inf).min(1).values
    return torch.stack([nearest, p[:, 7], (a[..., 4]>0).float().sum(1)], 1)


def fit(pool, total, synthetic):
    # Project centered action returns onto existing raw observation columns.
    # For a KL penalty of 0.08 the unconstrained logit shift is Q/0.08.
    d = len(COLS)
    gram = torch.zeros(d, d, dtype=torch.float64)
    rhs = torch.zeros(d, 9, dtype=torch.float64)
    stats, keys = [], []
    for start in range(0, total, 2048):
        n = min(2048, total-start)
        p, a = generate(pool, n) if synthetic else (x[start:start+n] for x in pool)
        x = encode(p, a).double()
        q = simulate(p, a, 1)[:, :, 0].double()
        gram += x.T @ x
        rhs += x.T @ (q - q.mean(1, keepdim=True))
        stats.append(summary(p, a))
        keys.append(torch.cat([p[:, :2], x[:, 5:7], x[:, 25:27]], 1))
        if (start+n) % 262144 == 0:
            print('trained', start+n, flush=True)
    keys = torch.cat(keys).numpy()
    distinct = len(np.unique(keys, axis=0))
    if synthetic and distinct != total:
        raise ValueError(f'Only {distinct} distinct geometries')
    weights = torch.linalg.solve(gram/total + .0001*torch.eye(d), rhs/total).T/.08
    return weights.float(), dict(states=total, distinct=distinct,
                                 means=torch.cat(stats).mean(0).tolist())


@torch.no_grad()
def save(base, weights, path):
    model = PPO.load(base, device='cpu')
    head = model.policy.action_net
    assert head.in_features == 4106
    head.weight[:, [9+i for i in COLS]] += weights
    model.policy.optimizer.state.pop(head.weight, None)
    model.save(path)


@torch.no_grad()
def evaluate(paths, runs, variants):
    obs, outcomes, groups = [], [], []
    for run in runs:
        rows = list(samples(run))
        p, a = pack(rows)
        o = torch.from_numpy(np.stack([r[0] for r in rows]))
        obs.append(o)
        print(run.name, len(rows), 'feature MAE', (o[:, COLS]-encode(p,a)).abs().mean().item(), flush=True)
        groups.append(len(rows))
        for i in range(0, len(rows), 16):
            outcomes.append(simulate(p[i:i+16], a[i:i+16], variants))
    scores = torch.cat(outcomes)
    result = dict(groups=groups, variants=variants)
    for name, path in paths.items():
        policy = PPO.load(path, device='cpu').policy
        prob = policy.action_net(features(policy, torch.cat(obs))).softmax(-1)
        expected = (prob[..., None]*scores).sum(1)
        greedy = scores[torch.arange(len(prob)), prob.argmax(1)]
        if name == 'previous':
            prev = expected
        delta = expected[:, 0]-prev[:, 0]
        result[name] = dict(expected=expected.mean(0).tolist(), greedy=greedy.mean(0).tolist(),
                            delta=delta.mean().item(), se=(delta.std()/len(delta)**.5).item(),
                            by_run=[v.mean().item() for v in delta.split(groups)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, default=Path('models/arena/thousand'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--states', type=int, default=2097152)
    parser.add_argument('--variants', type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(3)
    require_arena_space(args.out)
    args.out.mkdir(parents=True, exist_ok=False)
    history = json.loads((args.previous/'metrics.json').read_text())
    runs = [Path('models/live-linux')/name for name in history['runs']]
    h = history['holdout']
    previous = args.previous/'candidate.zip'
    start = perf_counter()
    pool = pack([row for run in runs[:-h] for row in samples(run)])
    paths = dict(previous=previous, original=runs[-h-1]/'policy_final.zip')
    report = dict(runs=history['runs'], seed=731)
    for name, count in [('control', len(pool[0])), ('population', args.states)]:
        torch.manual_seed(731)
        weights, report[name] = fit(pool, count, name=='population')
        paths[name] = args.out/(name+'.zip')
        save(previous, weights, paths[name])
    report['training_seconds'] = perf_counter()-start
    print(report, flush=True)
    torch.manual_seed(419)
    report['evaluation'] = evaluate(paths, runs[-h:], args.variants)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out/'metrics.json').write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
