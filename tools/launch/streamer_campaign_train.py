"""Direct offline Streamer reward swaps on uninterrupted wave-one campaigns."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from random import Random
import time

import numpy as np

from tools.launch.streamer_arena import (ESCAPE_METRICS, ESCAPE_SWAPS, OBJECTIVE,
                                        LINK_SWAPS, PROFILES, collect,
                                        load_candidate, projection, sim, utility)
from tools.launch.streamer_campaign import HORDE, duration, encounter, opening
from tools.launch import streamer_income
from tools.launch.streamer_parallel import WORKERS, parallel
from tools.launch.streamer_progression import Catalog, Loadout, shop_policy
from tools.launch.streamer_shop import BASE, RUNS, games
from v4.live_storage import require_arena_space
from v4.practice.runtime import append_json, atomic_json, digest, weights
from v4.streamer_shop import freeze, validate


SWAPS = [*PROFILES, (.95,1.6,.30)]
CONTEXT = (5,6,7)
LOSS_SOURCES = ('ordinary_body','elite_body','projectile','indicator')
STATS = ('entered','cleared','seconds','kills','materials','passive','bag','hp_lost',
         'healed','crates','fruit','trees','shots','first_hits','impacts','misses',
         'criticals','flight_seconds','boss_finishes','damage','armor','max_hp',
         'weapons','tier_sum','opening_cash','opening_level','buys','paid','rerolls',
         'upgrades','elite_starts','horde_starts','targeted_damage_ratio','finished_damage_ratio',
         'drop_value','picked_up','moving_cash','exposed_moving_cash','exposed_still_cash',
         'bosses_left',*ESCAPE_METRICS,'body_hits','ranged_hits',
         *(f'hp_lost_{kind}' for kind in LOSS_SOURCES))


def simulate(lib, catalog, menus, seed, actor, reward, links, escape, *, final_builds=None):
    if final_builds is None:
        builds = [Loadout() for _ in menus]
        waves = range(1,21)
    else:
        # Direct boss practice has no preceding fights, income or shops.
        if menus or not final_builds:
            raise ValueError('Expected only recorded final-wave loadouts')
        builds = final_builds
        waves = (20,)
    n = len(builds)
    routes = [catalog.route(Random(seed+i)) for i in range(n)]
    active = np.ones(n, bool)
    values = np.zeros((20,len(STATS)))
    total = common = 0.
    actor = np.ascontiguousarray(actor, np.float32)
    if actor.shape != (9,35) or not np.isfinite(actor).all():
        raise ValueError('Bad movement weights')
    for wave in waves:
        if not active.any():
            break
        length = duration(wave)
        ticks = length*sim.HZ
        inputs, options = zip(*(opening(b, wave, roll_crit=True) for b in builds))
        rows = np.stack(inputs)
        if final_builds is not None and np.any(rows[:,0]!=20):
            raise ArithmeticError('Non-final row in boss training')
        rows[~active,5] = 0
        entries = rows.copy()
        arrivals = np.zeros((n,ticks,2), np.float32)
        attrs = np.asarray([b.attributes() for b in builds], np.float32)
        if attrs.shape != (n,16):
            raise ValueError('Incompatible campaign attributes')
        # Keep the same index and independent per-wave RNG for both signs of
        # a perturbation, even when earlier deaths or rerolls diverge.
        wave_seed = (seed+wave*0x9e3779b9) % 2**32
        indices = np.flatnonzero(active).tolist()
        for i in indices:
            bosses, hordes = routes[i]
            horde = wave in hordes
            rows[i,HORDE] = horde
            if wave in bosses:
                entries[i] = encounter(rows[i], bosses[wave], Random(wave_seed+i))
            scale = max(.1, 1+.01*builds[i].stats['number_of_enemies'])
            arrivals[i] = catalog.spawns(wave,horde,Random((wave_seed+i)^0xbf58476d))
            arrivals[i,:,0] *= scale
        worlds = sim.initialize(lib, rows, wave_seed)
        lib.campaign_start(worlds,n,np.asarray(options,np.float32))
        details = np.empty((n,14),np.float32)
        lib.campaign_train(worlds,n,sim.initialize(lib,entries,wave_seed),attrs,arrivals,actor,ticks,details)
        outcomes = sim.results(lib,worlds,ticks)
        # Native loss is assigned to the first damaging source in a tick,
        # after dodge, immunity, armor and the remaining HP cap.
        loss = np.empty((n,11),np.float32)
        lib.damage_sources(worlds,n,loss)
        by_source = np.column_stack((loss[:,:8].sum(axis=1),loss[:,8:]))
        v = outcomes[active]
        d = details[active]
        if (not np.isfinite(v).all() or not np.isfinite(d).all() or
                np.any(v[:,5] > v[:,20]) or
                not np.allclose(by_source[active].sum(axis=1),v[:,3],rtol=1e-6,atol=1e-5) or
                np.any(v[:,22] < v[:,25]) or np.any(np.diff(v[:,23:26],axis=1)<0) or
                np.any(v[:,26]>v[:,6]) or np.any(v[:,27]>v[:,11]+1e-5) or
                (wave>=11 and np.any(v[:,22] < 1)) or (wave<11 and np.any(v[:,22:])) or
                np.any(v[:,7] != v[:,9]+v[:,15]) or np.any(v[:,15] > v[:,14]) or
                np.any(d[:,5] < d[:,6]+d[:,8]) or np.any(d[:,1] >= (4+d[:,0])**2)):
            raise ArithmeticError('Inconsistent forecast, cash, weapon, or XP accounting')
        # Pay provisional credit on the change in the bag. When a carried
        # drop is collected later its advance is deducted exactly once.
        credit = v.copy()
        credit[:,14] = v[:,15]+v[:,19]-np.array([builds[i].bank for i in indices])
        total += float(utility(credit,wave,length,reward,links=links,escape=escape).sum())
        common += float(utility(credit,wave,length).sum())
        for i in indices:
            b, r, detail = builds[i], outcomes[i], details[i]
            active[i] = bool(r[1])
            prior = b.buys, b.paid, b.rerolls, b.upgrades
            opening_stats = (b.stats['armor'],b.stats['max_hp'],len(b.weapons),
                             sum(b.weapons),b.cash,b.level)
            if active[i] and wave < 20:
                levels = b.earn(r, detail)
                rng = Random((wave_seed+i)^0xd1b54a32)
                b.intermission(wave, catalog, menus[i], rng, levels, int(detail[2]))
                if b.cash < 0 or b.bank < 0 or b.level != b.upgrades or len(b.weapons)>6:
                    raise ArithmeticError('Inconsistent shop state')
            changes = np.subtract((b.buys,b.paid,b.rerolls,b.upgrades), prior)
            values[wave-1] += (1,r[1],r[8],r[6],r[7],r[9],r[19],r[3],r[4],
                               *detail[2:11],detail[12],detail[13],*opening_stats,*changes,
                               int(wave in routes[i][0]),int(wave in routes[i][1]),*r[12:19],detail[11],
                               *r[20:28],r[20]-r[5],r[5],*by_source[i])
    # Count all scheduled waves, including any a campaign did not reach.
    return total/(len(waves)*n), common/(len(waves)*n), values


def combat_rates(rows):
    """Use exposure time for hits and the number of route probes for closures."""
    totals = Counter()
    for row in rows:
        totals.update(row)
    seconds = totals['seconds']
    probes = totals['exit_checks']
    return dict(seconds=seconds,checks=int(probes),hits=int(totals['damage_hits']),
                hits_per_minute=60*totals['damage_hits']/seconds if seconds else None,
                body_hits_per_minute=60*totals['body_hits']/seconds if seconds else None,
                ranged_hits_per_minute=60*totals['ranged_hits']/seconds if seconds else None,
                hp_lost_per_minute=60*totals['hp_lost']/seconds if seconds else None,
                hp_lost_per_minute_by_source={
                    kind:60*totals[f'hp_lost_{kind}']/seconds if seconds else None
                    for kind in LOSS_SOURCES},
                kills_per_minute=60*totals['kills']/seconds if seconds else None,
                contact_fraction=totals['contact_ticks']/(sim.HZ*seconds) if seconds else None,
                closed_fraction=[totals[key]/probes if probes else None
                                 for key in ('closed_050','closed_100','closed_150')])


def late_rates(rows):
    return combat_rates(rows[10:])


def report(data):
    rows = [dict(zip(STATS,row.tolist())) for row in data]
    n = rows[0]['entered']
    sums = Counter()
    for r in rows:
        sums.update(r)
    if any(left['cleared'] != right['entered'] for left,right in zip(rows, rows[1:])):
        raise ArithmeticError('Campaign count changed during intermission')
    return dict(campaigns=int(n),mean_waves=sums['cleared']/n,entered_20=int(rows[-1]['entered']),
                late=late_rates(rows),
                clears=int(rows[-1]['cleared']),boss_finishes=int(sums['boss_finishes']),
                simulated_seconds=sums['seconds'],hit_rate=sums['first_hits']/max(1,sums['shots']),
                mean_flight_ms=1000*sums['flight_seconds']/max(1,sums['first_hits']),
                totals=dict(sums),waves=rows)


def campaign_basis(focus=False, *, warning_focus=False):
    movement = np.pad(projection(), ((0,0),(0,0),(0,len(CONTEXT))))
    if warning_focus:
        # Only the radial and perpendicular responses to the nearest
        # visible warning. A one-SD probe of 60 in the existing head
        # matches the scale of the short sweep fits.
        return movement[10:12]*400
    if focus:
        # Fit the existing movement observations alone. At sigma .025 a
        # one-SD probe is 43.2 for the projectile path and 27 for contact,
        # compared with observed head magnitudes around 492 and 264.
        # The stop, persistence, income and pickup coefficients stay frozen.
        scales = np.repeat([2.,3.,5.,5.,5.,50.,6.,5.],2)
        movement[:16] *= scales[:,None,None]
        movement[18:21] *= np.array([48.,24.,5.])[:,None,None]
        return np.concatenate((movement[:16],movement[18:21]))
    # A joint perturbation follows the existing income fitter's scale.
    # Independent perturbations can change its direction and magnitude.
    # All parameters start at zero. No forced stops or outside actions.
    bank = np.zeros((5,9,35))
    bank[:,0,[32,33,34,6]] = np.vstack((np.array(streamer_income.FIRST)*16,
                                        np.diag([75,75,125,55])))
    return np.concatenate((movement,bank))


def campaign_workers(requested, pairs):
    """Leave CPU time for 1080p capture and both encoders during a live match."""
    if requested is None:
        runtime = os.environ.get('XDG_RUNTIME_DIR')
        feed = runtime and (Path(runtime)/'systemd/transient/brotato-hime-feed.service').exists()
        requested = max(1, WORKERS//4) if feed or sim.live_training() else WORKERS
    return min(requested, 2*pairs)


def train(args):
    import torch
    torch.set_num_threads(1)
    out = args.out
    require_arena_space(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    names = games()
    source = json.loads(args.source.read_bytes())
    policy = freeze(Path.cwd(), out)
    shop = json.loads((out/'shop-frozen.json').read_bytes())
    trade, cap = validate(shop), shop['budget']['cap']
    lib = sim.build(out, streamer=True)
    catalog = Catalog(names)
    model = load_candidate(source)
    # Include recent combat and both final bosses in the compact actor fit.
    late = [name for name in names if json.loads((RUNS/name/'verified-game.json').read_bytes())['wave']==20]
    samples = list(dict.fromkeys([*late[-2:], *names[-2:]]))
    rows = np.concatenate([collect([name],5)[0] for name in samples])
    prior, fit = sim.distill(lib,rows,model,separate_paths=True,context=CONTEXT)
    basis = campaign_basis(args.dodge_focus,warning_focus=args.warning_focus)
    seed_rng = np.random.default_rng(args.seed)
    theta = np.zeros(len(basis))
    data = np.zeros((20,len(STATS)))
    count = args.rounds*len(SWAPS)
    target = count*args.pairs*2*args.batch
    manifest = dict(mode='direct_continuous',source=source,shop=policy,seed=args.seed,
                    dodge_focus=args.dodge_focus,warning_focus=args.warning_focus,
                    paired_training_blocks=args.dodge_focus and args.rounds>=2,
                    objective=OBJECTIVE,escape_swaps=ESCAPE_SWAPS,lookahead_seconds=[.5,1.,1.5],
                    arena=digest(out/'continuous.so'),profiles=SWAPS,links=LINK_SWAPS,
                    rounds=args.rounds,pairs=args.pairs,batch=args.batch,target=target,
                    training_games=names,distill_games=samples,fit=fit,
                    schedules=len(set(catalog.schedules)),workers=campaign_workers(args.workers,args.pairs),
                    timed_schedules={str(k):len(v) for k,v in catalog.timed.items()},
                    binned_schedules={str(k):len(v) for k,v in catalog.binned.items()})
    atomic_json(out/'run.json',manifest)
    print('Starting',target,'campaigns from wave 1 with',manifest['schedules'],'schedules',flush=True)
    history = []
    width = len(SWAPS)*max(1,args.rounds//4)
    schedule = []
    for generation in range(count):
        k = generation % len(SWAPS)
        noise = seed_rng.standard_normal((args.pairs,len(theta)))
        seeds = seed_rng.integers(0,2**32,size=args.pairs).tolist()
        # Reuse early scenarios and perturbations in the last training block
        # to reduce noise in the trend. Both blocks update the same actor.
        if args.dodge_focus and args.rounds>=2:
            if generation<width:
                schedule.append((seeds,noise))
            if generation>=count-width:
                seeds,noise = schedule[generation-(count-width)]
        def worker(job):
            pair, sign = job
            delta = np.einsum('j,jkl->kl',theta+sign*.025*noise[pair],basis)
            menus = [shop_policy(out,trade,cap) for _ in range(args.batch)]
            return simulate(lib,catalog,menus,seeds[pair],prior+delta,SWAPS[k],LINK_SWAPS[k],ESCAPE_SWAPS[k])
        jobs = [(p,sign) for p in range(args.pairs) for sign in (1,-1)]
        workers = campaign_workers(args.workers,args.pairs)
        results = list(parallel(worker,jobs,workers=workers))
        scores = np.array([r[0] for r in results]).reshape(-1,2)
        gaps = scores[:,0]-scores[:,1]
        grad = gaps @ noise / args.pairs
        theta += .018*grad/max(1e-10,np.linalg.norm(grad))
        if args.dodge_focus:
            theta = np.clip(theta,-.08,.08)
        group = sum(r[2] for r in results)
        data += group
        item = report(group)
        item.update(generation=generation+1,workers=workers,profile=k+1,reward=SWAPS[k],links=LINK_SWAPS[k],
                    escape_weight=ESCAPE_SWAPS[k],training_seeds=seeds,
                    objective=float(scores.mean()),common_score=float(np.mean([r[1] for r in results])),
                    paired_abs_gap=float(np.mean(np.abs(gaps))),theta=theta.tolist())
        append_json(out/'training.jsonl', item)
        history.append(item)
        summary = report(data)
        summary.update(phase='training',progress=(generation+1)/count,elapsed=time.monotonic()-start,
                       target=target,updates=generation+1)
        atomic_json(out/'progress.json',summary)
        print(f"{generation+1}/{count}  {summary['campaigns']} campaigns  mean cleared {item['mean_waves']:.2f}"
              f"  reached 20 {item['entered_20']}  clears {item['clears']}  elapsed {summary['elapsed']:.1f}s",flush=True)
    delta = np.einsum('j,jkl->kl',theta,basis)
    if args.dodge_focus and np.any(delta[:,[0,5,*range(6,15),27,28,32,33,34]]):
        raise ArithmeticError('Unexpected change outside the movement fit')
    if args.warning_focus and (np.any(delta[:,:21]) or np.any(delta[:,23:])):
        raise ArithmeticError('Unexpected change outside the warning response')
    sim.apply_delta(model,delta[:,:32],columns=sim.STREAMER_COLS)
    streamer_income.apply(model,(*delta[0,32:],0.))
    path = out/'continuous.zip'
    model.save(path)
    selected = dict(path=str(path),sha256=digest(path),weights=weights(model),
                    trained_from=source['path'],mode=manifest['mode'],updates=count,
                    context_update=delta[0,32:].tolist(),objective=OBJECTIVE,
                    dodge_focus=args.dodge_focus,warning_focus=args.warning_focus)
    if selected['weights'] == source['weights']:
        raise ArithmeticError('No model update')
    load_candidate(selected)  # checkpoint serialization integrity only
    atomic_json(out/'training-choice.json',selected)
    def block(items):
        waves=[Counter() for _ in range(20)]
        for row in items:
            for dest,src in zip(waves,row['waves']):
                dest.update(src)
        return dict(campaigns=sum(r['campaigns'] for r in items),
                    late=late_rates(waves),
                    common_score=float(np.mean([r['common_score'] for r in items])),
                    mean_waves=float(np.mean([r['mean_waves'] for r in items])),
                    reached_20=sum(r['entered_20'] for r in items),
                    clears=sum(r['clears'] for r in items),
                    stationary_income=sum(r['totals']['passive'] for r in items))
    if args.rounds>=2:
        summary.update(first=block(history[:width]),last=block(history[-width:]))
    summary.update(phase='fit_complete',elapsed=time.monotonic()-start,checkpoint=selected)
    atomic_json(out/'progress.json',summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--source',type=Path,default=BASE/'best.json')
    cli.add_argument('--seed',type=int,default=718233)
    cli.add_argument('--rounds',type=int,default=2)
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--pairs',type=int,default=16)
    cli.add_argument('--dodge-focus',action='store_true',
                     help='Train movement responses while holding income and pickup weights fixed')
    cli.add_argument('--warning-focus',action='store_true',
                     help='Restrict movement training to responses to the nearest visible attack warning')
    cli.add_argument('--workers',type=int,help='Override automatic worker count during live capture')
    args = cli.parse_args()
    if args.warning_focus:
        args.dodge_focus = True
    if min(args.batch,args.pairs,args.rounds)<1 or args.batch>512 or (args.workers is not None and args.workers<1):
        cli.error('Expected positive sizes, batch at most 512')
    os.umask(0o077)
    train(args)


if __name__ == '__main__':
    main()
