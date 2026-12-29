"""Continuous, offline Bull training and paired policy evaluation for waves 7–9."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from brotato_ai.domain.bull import shop_hit
from v4.live_storage import open_log, require_arena_space

LIVE = Path('models/live-linux')
PREVIOUS = Path('models/arena/population/population.zip')
INPUT, OBS, HZ = 192, 4097, 24
NAMES = ('baby_alien', 'charger', 'slasher', 'spitter', 'bruiser',
         'horned_bruiser', 'chaser', 'fin_alien')
TYPES = {name: i for i, name in enumerate(NAMES)}
METRICS = ('reward', 'survival', 'hp', 'loss', 'healed', 'hits', 'kills', 'wallet',
           'seconds', 'arrivals', 'initial_hp')
COLS = [0, 1, 2, 3, 4, *range(16, 25), *range(32, 36), *range(40, 44),
        *range(192, 196), 352, 353]
STREAMER_COLS = COLS[:20]+[733,734]+COLS[22:]
RISK = 3912
# Use fixed rates from arrival counts divided by observed seconds in the six training runs.
RATES = {7: 4.7, 8: 3.2, 9: 8.15}


def build(out, *, streamer=False):
    dest = out.resolve() / 'continuous.so'
    subprocess.run([sys.executable, '-m', 'ziglang', 'cc', '-O3', '-march=native',
                    '-ffast-math', *(['-DSTREAMER'] if streamer else []), '-shared', '-fPIC', 'native/bull_continuous.c',
                    '-o', str(dest), '-lm'], check=True)
    return load(dest)


def load(path):
    lib = ct.CDLL(str(path.resolve()))
    arr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
    f, b, i, u = arr('float32'), arr('uint8'), ct.c_int, ct.c_uint32
    lib.world_size.restype = ct.c_size_t
    if hasattr(lib,'row_floats'):
        lib.row_floats.restype = ct.c_size_t
    lib.input_width = lib.row_floats() if hasattr(lib,'row_floats') else INPUT
    lib.metric_width = lib.metric_count() if hasattr(lib,'metric_count') else len(METRICS)
    if lib.metric_width not in (len(METRICS),len(METRICS)+1,20,28):
        raise ValueError('Incompatible arena result width')
    metrics=np.ctypeslib.ndpointer(dtype='float64',shape=(lib.metric_width,),flags='C_CONTIGUOUS')
    signatures = dict(initialize=[b, f, i, u, i], step_batch=[b, i, arr('int32')],
                      results=[b, i, i, f], rollout=[f, i, u, i, u, i, f, metrics, arr('uint32')])
    signatures['observe'] = [b, i, f, f]
    if hasattr(lib,'probe_route'):
        signatures['probe_route']=[b,i,f,i,f]
    if hasattr(lib,'campaign_start'):
        signatures.update(campaign_start=[b,i,f],campaign_rate=[b,i,f],
                          campaign_encounter=[b,i,b],campaign_result=[b,i,f])
    if hasattr(lib,'campaign_train'):
        signatures['campaign_train']=[b,i,b,f,f,f,i,f]
    if hasattr(lib,'damage_sources'):
        signatures['damage_sources']=[b,i,f]
    if hasattr(lib,'loose_materials'):
        signatures['loose_materials']=[b,i,f]
    if hasattr(lib,'roster_counts'):
        signatures['roster_counts']=[b,i,f]
    if hasattr(lib,'replay_commands'):
        signatures['replay_commands']=[b,i,arr('int32'),i]
    if hasattr(lib,'contact_projection'):
        signatures['contact_projection'] = [b,i,f]
    for key, args in signatures.items():
        fn = getattr(lib, key)
        fn.argtypes, fn.restype = args, None
    return lib


def record(row, previous, immunity, *, rates=RATES, shot=None):
    wave = row['wave']
    stats = row['stats']
    enemies, shots, coins = row['nearby'][:12], row['incoming'][:12], row['nearby_materials'][:4]
    r = np.zeros(INPUT, np.float32)
    regen = stats['hp_regeneration']
    r[:20] = (wave, row['width'], row['height'], row['x'], row['y'], row['hp'], row['max_hp'],
              450*(1+stats['speed']/100), stats['armor'], stats['dodge'],
              (regen+1.25)/11.25 if regen > 0 else 0, shop_hit(stats) if shot is None else shot, rates[wave],
              len(enemies), len(shots), len(coins), row['enemies'], previous, immunity, row['left'])
    for i, a in enumerate(enemies):
        r[24+8*i:32+8*i] = (a['dx'], a['dy'], a['vx'], a['vy'], a['hp'], a['radius'],
                              a['hit'] or 7, TYPES.get(a['id'], 0))
    for i, a in enumerate(shots):
        r[120+5*i:125+5*i] = (a['dx'], a['dy'], a['vx'], a['vy'], a['radius'] or 17)
    for i, a in enumerate(coins):
        r[180+3*i:183+3*i] = a[:3]
    if not np.isfinite(r).all() or min(r[1:3]) <= 48 or r[6] <= 0:
        raise ValueError('Invalid arena dimensions, health or nonfinite value')
    return r


def collect(runs, seconds=5, *, character='character_bull', rates=RATES, encode=record, annotate=None, ticks=None):
    """Snapshot selection uses only current/past measurements, never future survival."""
    rows, actions, real, groups = [], [], [], []
    for group, name in enumerate(runs):
        run = LIVE / name
        if json.loads((run/'config.json').read_text())['character'] != character:
            raise ValueError(name)
        m = run/'match-001'
        tracked=[]
        def log_records(stream):
            for d in map(json.loads,stream):
                if annotate and d.get('boss_context'):
                    tracked.append(d)
                yield d
        with open_log(m/'decisions.jsonl', 'rt') as stream:
            decisions = [(d['wave_number'], d['timestamp_ms'], d['final_action'])
                         for d in log_records(stream) if d['wave_number'] in rates]
        with (m/'damage.jsonl').open() as stream:
            damage = list(map(json.loads, stream))
        with (m/'combat.jsonl').open() as stream:
            combat = list(map(json.loads, stream))
        if annotate:
            annotate(combat,tracked)
        for wave in rates:
            block = [r for r in combat if r['wave']==wave]
            commands = [(ms, a) for w, ms, a in decisions if w == wave]
            if not block or not commands:
                continue
            ms, act = np.array(commands).T
            if np.any((act<0) | (act>=9)) or np.any(np.diff(ms)<0):
                raise ValueError(f'Invalid actions or timestamps in {name}')
            times = np.array([d['time'] for d in damage if d['wave']==wave])
            for j, r in enumerate(block):
                if r['left'] < seconds or r['hp'] <= 0 or (not r.get('_elite') and r['time']-block[0]['time'] < 3000):
                    continue
                prior = np.searchsorted(ms, r['time']) - 1
                t = r['time'] + np.arange(seconds*HZ)*1000/HZ
                ix = np.clip(np.searchsorted(ms, t, side='right')-1, 0, len(ms)-1)
                recent = times[times<=r['time']]
                immunity = max(0, (10 if annotate else 6)-round((r['time']-recent[-1])*HZ/1000)) if len(recent) else 0
                rows.append(encode(r, act[prior] if prior>=0 else 0, immunity))
                if ticks is not None:
                    ticks.append(r['tick'])
                actions.append(act[ix])
                groups.append(group)
                # Replay calibration only on complete recorded intervals.
                end = min(block[j:], key=lambda b: abs(b['left']-r['left']+seconds))
                duration = r['left']-end['left']
                gained = end['hp_regained']-r['hp_regained']
                # A level-up can increase both current and maximum HP. Measure
                # Streamer damage from events, excluding the starting tick.
                lost = r['hp']-end['hp']+gained
                if annotate:
                    lost = sum(d['lost'] for d in damage if d['wave']==wave and
                               r['tick']<d['tick']<=end['tick'])
                actual = [lost, gained, end['kills']-r['kills'],
                          end['wallet']-r['wallet']]
                real.append(np.array(actual)/max(.01, duration) if abs(duration-seconds)<.65 else [np.nan]*4)
    return (np.stack(rows), np.array(actions, np.int32).T.copy(),
            np.array(real), np.array(groups))


def native_rows(lib, rows):
    """Preserve the original Bull stride and support archived 192-float arenas."""
    width=lib.input_width
    sizes=(192,193,194,195,219,299,890,1066,1068,1069,1086,1087,1088,1091)
    if rows.ndim != 2 or rows.shape[1] not in sizes or width not in sizes:
        raise ValueError('Unexpected row width')
    if rows.shape[1]<width:
        return np.pad(rows,((0,0),(0,width-rows.shape[1])))
    return np.ascontiguousarray(rows[:,:width])


def initialize(lib, rows, seed, augment=False):
    rows=native_rows(lib,rows)
    if np.any(rows[:, 13:16] > [12, 12, 4]) or np.any((rows[:, 17]<0) | (rows[:, 17]>=9)):
        raise ValueError('Invalid actor counts or previous action')
    worlds = np.empty((len(rows), lib.world_size()), dtype=np.uint8)
    lib.initialize(worlds, rows, len(rows), seed, int(augment))
    return worlds


def results(lib, worlds, ticks):
    out = np.empty((len(worlds), lib.metric_width), np.float32)
    lib.results(worlds, len(worlds), ticks, out)
    return out


def replay(lib, data):
    rows, actions, real, groups = data
    worlds = initialize(lib, rows, 3601)
    for a in actions:
        lib.step_batch(worlds, len(rows), a)
    simulated = results(lib, worlds, len(actions))[:, [3, 4, 6, 7]] * (HZ/len(actions))
    result = {}
    for w in RATES:
        which = (rows[:, 0]==w) & np.isfinite(real[:, 0])
        if which.any():
            result[w] = dict(n=int(which.sum()), measured=real[which].mean(0).tolist(),
                             simulated=simulated[which].mean(0).tolist())
    return result


def training_runs():
    return json.loads(PREVIOUS.with_name('metrics.json').read_text())['runs'][:-2]


def observe(lib, worlds):
    from v4.combat_base import _hash_pair
    obs = np.empty((len(worlds), OBS), np.float32)
    lib.observe(worlds, len(worlds), obs, np.array([_hash_pair(n) for n in NAMES], np.float32))
    return obs


def policy_eval(model, obs):
    import torch
    with torch.inference_mode():
        policy = model.policy
        return policy.action_net(policy.pi_features_extractor(torch.from_numpy(obs))).numpy()


def actor_columns(lib):
    return STREAMER_COLS if getattr(lib,'input_width',INPUT)>=INPUT+3 else COLS


def distill(lib, pool, model, *, separate_paths=False, context=()):
    """Approximate the frozen actor for high-volume rollouts, never for final tests."""
    random = np.random.default_rng(714)
    rows = pool[random.integers(len(pool), size=640)]
    worlds = initialize(lib, rows, 1836, True)
    xx, yy, paths = [], [], []
    direct = np.zeros((9,3))
    if separate_paths:
        head = model.policy.action_net.weight.detach().cpu().numpy()
        direct = np.stack([np.diag(head[:,9+RISK+j*9:9+RISK+(j+1)*9]) for j in range(3)], axis=1)
    for i in range(36):
        obs = observe(lib, worlds)
        y = policy_eval(model, obs)
        alive = obs[:, 4]>0
        x = np.column_stack([np.ones(len(rows)), obs[:, [*actor_columns(lib), *context]]])
        xx.append(x[alive])
        yy.append(y[alive])
        if separate_paths:
            raw = obs[alive, RISK:RISK+27].reshape(-1,3,9)
            paths.append(np.einsum('ija,aj->ia',raw,direct))
        actions = (y+random.gumbel(size=y.shape)).argmax(1).astype(np.int32)
        lib.step_batch(worlds, len(rows), actions)
    x, y = np.vstack(xx), np.vstack(yy).astype(float)
    y -= y.mean(1, keepdims=True)
    path = np.vstack(paths) if separate_paths else np.zeros_like(y)
    path -= path.mean(1,keepdims=True)
    k = int(.9*len(x))
    coeff = np.linalg.solve(x[:k].T@x[:k] + np.eye(x.shape[1])*1., x[:k].T@(y[:k]-path[:k]))
    prediction = x[k:]@coeff + path[k:]
    fit = dict(frames=k, r2=1-np.mean((prediction-y[k:])**2)/np.var(y[k:]),
               top_match=np.mean(prediction.argmax(1)==y[k:].argmax(1)))
    # Keep the original 32 columns in place for movement head updates.
    return np.column_stack((coeff[:29].T,direct,coeff[29:].T)), fit


def basis():
    """Tie rotated action-head coefficients across directions. All signs are learned."""
    from brotato_ai.domain.actions import ACTION_VECTORS
    directions = np.array(list(ACTION_VECTORS.values()))
    mats = []
    for col, scale in [(0, 1.5), (2, 2), (14, 6), (16, 2), (18, 5), (20, 2),
                       (22, 5), (24, 1.5), (26, 5)]:
        for d in (directions, directions[:, ::-1]*[1, -1]):
            m = np.zeros((9, 32))
            m[:, col+1:col+3] = d*scale
            mats.append(m)
    for col, scale in [(29, 6), (30, 5), (31, 2)]:
        m = np.zeros((9, 32))
        m[:, col] = scale
        mats.append(m)
    for v in (np.eye(9), directions@directions.T):
        m = np.zeros((9, 32))
        m[:, 6:15] = v
        mats.append(m)
    for group, col in [(slice(0,1), 0), (slice(0,1), 5), (slice(5,9), 0)]:
        m = np.zeros((9, 32))
        m[group, col] = 1
        mats.append(m)
    return np.stack(mats)


def apply_delta(model, delta, *, columns=COLS):
    import torch
    head = model.policy.action_net
    assert head.in_features == OBS+9
    with torch.no_grad():
        head.bias.add_(torch.tensor(delta[:, 0], dtype=torch.float32))
        head.weight[:, [9+i for i in columns]] += torch.tensor(delta[:, 1:29], dtype=torch.float32)
        for j in range(3):
            for a in range(9):
                head.weight[a, 9+RISK+9*j+a] += float(delta[a, 29+j])
        for param in head.parameters():
            model.policy.optimizer.state.pop(param, None)


def save_model(model, delta, path, *, columns=COLS):
    apply_delta(model, delta,columns=columns)
    model.save(path)


def live_training():
    """Choose conservative defaults while real game capture shares the CPU."""
    try:
        run = (LIVE/'current').read_text().strip()
        return json.loads((LIVE/run/'session.json').read_text()).get('state') == 'running'
    except (OSError, ValueError):
        return False


def live_status():
    try:
        run = (LIVE/'current').read_text().strip()
        status = json.loads((LIVE/run/'match-001/status.json').read_text())
        return {'run': run, **{k:status.get(k) for k in ('wave','steps','time_scale','physics_hz')}}
    except (OSError, ValueError):
        return {}


def train(lib, args):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(min(3, args.threads))
    start = perf_counter()
    data = collect(training_runs())
    pool = data[0]
    model = PPO.load(PREVIOUS, device='cpu')
    prior, fit = distill(lib, pool, model)
    summary = dict(runs=training_runs(), templates=len(pool), calibration=replay(lib,data),
                   distillation=fit, seed=args.seed, generations=args.generations,
                   starts=args.states, prior=str(PREVIOUS), threads=args.threads)
    print(json.dumps(summary), flush=True)
    random = np.random.default_rng(args.seed)
    projection = basis()
    theta = np.zeros(len(projection))
    m, v = theta.copy(), theta.copy()
    pairs = 40
    batch, extra = divmod(args.states, args.generations*2*pairs)
    if extra or batch==0 or args.states>2**24:
        raise ValueError('Require a positive multiple of 80 * generations, at most 2^24 states')
    cells = np.empty(args.states, np.uint32)
    rollout_start = perf_counter()
    total_seconds = 0.
    with ThreadPoolExecutor(args.threads) as executor, (args.out/'train.jsonl').open('w') as log:
        for g in range(args.generations):
            progress = g/args.generations
            ticks = HZ*(5 if progress<.8 else 10)
            eps = random.standard_normal((pairs, len(theta)))
            noise = np.concatenate([eps, -eps])
            params = theta + (.32-.24*progress)*noise
            weights = np.ascontiguousarray(prior + np.einsum('ij,jkl->ikl',params,projection), np.float32)

            def sample(j):
                start_id = (g*2*pairs+j)*batch
                result = np.empty(len(METRICS), np.float64)
                lib.rollout(pool, len(pool), start_id, batch, args.seed, ticks, weights[j],
                            result, cells[start_id:start_id+batch])
                return result

            scores = np.array(list(executor.map(sample, range(2*pairs))))
            total_seconds += scores[:, 8].sum()*batch
            # Antithetic evolution strategy with independent initial conditions.
            rewards = scores[:, 0]
            grad = noise.T @ ((rewards-rewards.mean())/(rewards.std()+1e-8))/len(noise)
            m, v = .9*m+.1*grad, .99*v+.01*grad**2
            theta += (.18-.135*progress)*(m/(1-.9**(g+1)))/(np.sqrt(v/(1-.99**(g+1)))+1e-6)
            theta = np.clip(theta, -5., 5.)
            entry = dict(generation=g+1, starts=(g+1)*batch*2*pairs, horizon=ticks/HZ,
                         elapsed=round(perf_counter()-rollout_start,3),
                         metrics=dict(zip(METRICS, scores.mean(0))), theta=theta.tolist(), live=live_status())
            print(json.dumps(entry), file=log, flush=True)
            if (g+1)%5==0 or g==0:
                print(entry['starts'],entry['elapsed'],np.round(scores.mean(0),3),entry['live'],flush=True)
                np.savez(args.out/'progress.npz', prior=prior, theta=theta, projection=projection)
    summary.update(sim_seconds=total_seconds, rollout_wall_s=perf_counter()-rollout_start,
                   distinct_cells=int(np.count_nonzero(np.bincount(cells))), theta=theta.tolist())
    if summary['distinct_cells']!=args.states:
        raise RuntimeError('Duplicate starting geometry')
    delta = np.einsum('j,jkl->kl',theta,projection)
    save_model(model, delta, args.out/'bull.zip')
    summary['train_wall_s'] = perf_counter()-start
    (args.out/'training.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print('saved',args.out,'unique',summary['distinct_cells'],'seconds',summary['train_wall_s'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--states', type=int, default=10_000_000)
    parser.add_argument('--generations', type=int, default=100)
    parser.add_argument('--threads', type=int, default=1 if live_training() else 4)
    parser.add_argument('--seed', type=int, default=148721)
    args = parser.parse_args()
    require_arena_space(args.out)
    args.out.mkdir(parents=True, exist_ok=False)
    train(build(args.out), args)


if __name__ == '__main__':
    main()
