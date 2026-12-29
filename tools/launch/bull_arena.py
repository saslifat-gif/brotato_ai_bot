"""Offline short-horizon Bull movement training on local numerical snapshots."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO

from brotato_ai.domain.actions import ACTION_VECTORS
from brotato_ai.domain.bull import shop_hit
from v4.combat_policy import HierarchicalCombatVectorizer
from v4.live_storage import require_arena_space

DT = 1 / 24
STEPS = 6
DIRECTIONS = torch.tensor(list(ACTION_VECTORS.values()))


def xy(obj):
    return [obj['x'], obj['y']]


def samples(run):
    match = run / 'match-001'
    stats = {}
    with (match / 'combat.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            stats.setdefault(row['wave'], row['stats'])
    vector = HierarchicalCombatVectorizer()
    with (match / 'damage.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            # Start several decisions before contact. Omit the damage frame.
            frames = event['frames'][:-3]
            if len(frames) < 2 or event['wave'] not in stats:
                continue
            f = frames[-1]
            player = f['player']
            actors = []
            for kind in ('enemies', 'projectiles'):
                for a in f[kind]:
                    if not (a.get('hostile', True) and a.get('radius') and
                            a.get('position') and a.get('velocity')):
                        continue
                    actors.append([*xy(a['position']), *xy(a['velocity']),
                                   a['radius'] + player['radius'],
                                   a.get('health') or 1, kind == 'enemies'])
            if not actors:
                continue
            vector.reset()
            prev = 0
            for frame in frames:
                state = dict(frame, arena=event['arena'], published_at_ms=frame['time'],
                             wave={'number': event['wave']}, attack_indicators=frame['warnings'])
                obs = vector.build(state, prev)
                prev = frame['action'] or 0
            arena = event['arena']
            speed = np.linalg.norm(xy(player['velocity']))
            build = stats[event['wave']]
            if speed < 100:
                speed = 450 * (1 + build.get('speed', 0) / 100)
            yield obs, [*xy(player['position']), *xy(player['velocity']),
                        arena['width'], arena['height'], speed,
                        player['health'] / max(1, player['max_health']), shop_hit(build)], actors


def simulate(p, actors, variants):
    """Same velocity and input-lag draws for all nine actions within a scenario."""
    n = len(p)
    # State axes are snapshot, perturbation, action, then actor where applicable.
    x, y, vx, vy, w, h, speed, health, blast = p[:, None, None, :].unbind(-1)
    ax, ay, avx, avy, radius, hp, enemy = actors[:, None, None].unbind(-1)
    noise = .9 + .2 * torch.rand(n, variants, 1, actors.shape[1])
    lag = torch.rand(n, variants, 1) / 30
    dx, dy = DIRECTIONS.unbind(-1)
    hit = torch.zeros(n, variants, 9, dtype=torch.bool)
    kills = torch.zeros_like(hit, dtype=torch.float)
    for step in range(1, STEPS + 1):
        t = step * DT
        px = (x + vx * lag + dx * speed * (t - lag)).clamp(min=24).minimum(w - 24)
        py = (y + vy * lag + dy * speed * (t - lag)).clamp(min=36).minimum(h - 12)
        d2 = (ax + avx * noise * t - px[..., None]).square()
        d2 += (ay + avy * noise * t - py[..., None]).square()
        contact = ((d2 <= radius.square()) & (radius > 0)).any(-1)
        victims = ((d2 <= 200**2) & (enemy > 0) & (hp <= blast[..., None])).sum(-1)
        kills += (~hit & contact) * victims
        hit |= contact
    # First contact only. Value a productive blast less when health is scarce.
    reward = -.50 * hit.float() + .40 * health * (kills / 2).clamp(max=2)
    return torch.stack([reward, hit.float(), kills], -1).mean(1)


def dataset(runs, variants):
    rows = [row for run in runs for row in samples(run)]
    if not rows:
        raise ValueError('No usable Bull frames')
    obs = torch.from_numpy(np.stack([r[0] for r in rows]))
    results = []
    elapsed = 0.
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        actors = torch.zeros(len(batch), max(len(r[2]) for r in batch), 7)
        for j, (_, _, a) in enumerate(batch):
            actors[j, :len(a)] = torch.tensor(a)
        p = torch.tensor([r[1] for r in batch], dtype=torch.float32)
        start = perf_counter()
        results.append(simulate(p, actors, variants))
        elapsed += perf_counter() - start
    return obs, torch.cat(results), elapsed


@torch.no_grad()
def features(policy, obs):
    return torch.cat([policy.pi_features_extractor(x) for x in obs.split(128)])


def train(model, obs, scores, epochs):
    head = model.policy.action_net
    x = features(model.policy, obs)
    prior = head(x).detach().log_softmax(-1)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.0003)
    for _ in range(epochs):
        for ix in torch.randperm(len(x)).split(128):
            logp = head(x[ix]).log_softmax(-1)
            objective = scores[ix, :, 0] - .08 * (logp - prior[ix])
            loss = -(logp.exp() * objective).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    for param in head.parameters():
        model.policy.optimizer.state.pop(param, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path, help='Completed Bull runs in chronological order')
    parser.add_argument('--holdout', type=int, default=2)
    parser.add_argument('--variants', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = [p.resolve() for p in args.runs]
    if (not 0 < args.holdout < len(runs) or runs != sorted(set(runs))
            or min(args.variants, args.epochs) < 1):
        parser.error('Require ordered distinct runs, positive counts and a nonempty split')
    for run in runs:
        if json.loads((run/'config.json').read_text())['character'] != 'character_bull':
            parser.error(f'Expected Bull in {run}')
    require_arena_space(args.out)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    start = perf_counter()
    fit, test = runs[:-args.holdout], runs[-args.holdout:]
    model = PPO.load(fit[-1]/'policy_final.zip', device='cpu')
    torch.manual_seed(42)
    obs, scores, sim_s = dataset(fit, args.variants)
    learning = perf_counter()
    train(model, obs, scores, args.epochs)
    learn_s = perf_counter() - learning
    target = args.out/'candidate.zip'
    model.save(target)
    seconds = perf_counter() - start
    paths = len(obs) * args.variants * 9
    report = dict(runs=[p.name for p in runs], holdout=args.holdout, variants=args.variants,
                  epochs=args.epochs, snapshots=len(obs), paths=paths, ticks=paths*STEPS,
                  sim_s=sim_s, learn_s=learn_s, train_total_s=seconds,
                  sim_x=paths*STEPS*DT/sim_s, train_x=paths*STEPS*DT/seconds,
                  snapshots_s=len(obs)/seconds)
    print(report, flush=True)
    obs, scores, _ = dataset(test, args.variants)
    report['held_out_snapshots'] = len(obs)
    with torch.no_grad():
        for key, path in [('base', fit[-1]/'policy_final.zip'), ('candidate', target)]:
            policy = PPO.load(path, device='cpu').policy
            prob = policy.action_net(features(policy, obs)).softmax(-1)
            means = (prob[..., None] * scores).sum(1)
            report[key] = means.mean(0).tolist()
            report[key+'_greedy'] = scores[torch.arange(len(obs)), prob.argmax(1)].mean(0).tolist()
            if key == 'base':
                baseline = means
        delta = means[:, 0] - baseline[:, 0]
        report['reward_delta'] = delta.mean().item()
        report['snapshot_se'] = (delta.std()/len(delta)**.5).item() if len(delta)>1 else None
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.out/'metrics.json').write_text(result+'\n')
    print(result)


if __name__ == '__main__':
    main()
