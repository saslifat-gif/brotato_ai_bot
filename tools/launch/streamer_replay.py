"""Paired numerical checks against recorded controls. No fitting or game access."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.launch.streamer_arena import RATES,collect,sim
from tools.launch.streamer_parallel import parallel
from tools.launch.streamer_shop import RUNS
from v4.practice.runtime import atomic_json,digest


SOURCES=('basic','charger','slasher_or_pursuer','ranged','bruiser','horned_bruiser',
         'chaser','fin','elite_contact','projectile','indicator')


def forecast(lib,rows,actions,seeds,*,sources=None):
    total=np.zeros((len(rows),4))
    for seed in seeds:
        worlds=sim.initialize(lib,rows,seed)
        for step in actions:
            lib.step_batch(worlds,len(rows),step)
        total+=sim.results(lib,worlds,len(actions))[:,[3,4,6,7]]
        if sources is not None:
            values=np.empty((len(rows),len(SOURCES)),np.float32)
            lib.damage_sources(worlds,len(rows),values)
            sources+=values/len(seeds)
    return total/len(seeds)


def compare(rows,actual,old,new):
    def summary(mask):
        real=actual[mask]
        def metrics(values):
            predicted=values[mask]
            return dict(mean=predicted.mean(0).tolist(),
                        mae=np.abs(real-predicted).mean(0).tolist())
        summary=dict(n=len(real),real=real.mean(0).tolist(),after=metrics(new))
        if old is not None:
            summary['before']=metrics(old)
        return summary
    complete=np.isfinite(actual).all(axis=1)
    # Split on the recorded loss, never on either simulator's prediction.
    # Otherwise reducing all simulated threats can look good on safe routes
    # and conceal missed hits on the few routes under pressure.
    masks={'all':complete,'elite':complete&(rows[:,195]>0),'ordinary':complete&(rows[:,195]==0),
           'damaged':complete&(actual[:,0]>0),'unhurt':complete&(actual[:,0]==0)}
    masks.update({str(w):complete&(rows[:,0]==w) for w in RATES})
    return {key:summary(m) for key,m in masks.items() if m.any()}


def uncertainty(games,*,repeats=4000,seed=20113):
    """Resample entire paired games, keeping overlapping windows together."""
    result={}
    rng=np.random.default_rng(seed)
    for group in ('all','elite','ordinary','damaged','unhurt',*map(str,RATES)):
        samples=[v[group] for v in games.values() if group in v]
        if len(samples)<2:
            continue
        n=np.array([s['n'] for s in samples])[:,None]
        gain=np.array([s['before']['mae'] for s in samples])-np.array([s['after']['mae'] for s in samples])
        ix=rng.integers(len(n),size=(repeats,len(n)))
        change=(n*gain)[ix].sum(1)/n[ix].sum(1)
        result[group]=dict(games=len(n),repeats=repeats,seed=seed,
                           reduced_error_games=(gain>0).sum(0).tolist(),
                           reduction=((n*gain).sum(0)/n.sum()).tolist(),
                           interval95=np.percentile(change,[2.5,97.5],axis=0).tolist())
    return result


def check_income(match,ticks,rows,predictions,income,drops=None):
    """Compare native pickups with simulated pickups separately from other income."""
    from tools.launch.combat_review import income_windows,review
    links=match/'combat-links.jsonl.gz'
    report=match/'combat-review.json'
    if (not links.is_file() or not report.is_file()
            or any((match/f).stat().st_mtime_ns>links.stat().st_mtime_ns
                   for f in ('combat-events.jsonl','control-timing.jsonl'))):
        summary=review(match,save=True)
    else:
        summary=json.loads(report.read_bytes())
    actual=dict(income_windows(match,ticks,5))
    selected=[i for i,t in enumerate(ticks) if t in actual]
    if not selected:
        return dict(windows=0)
    columns=['kills','pickup_income','other_net']
    values=[predictions[:,2],predictions[:,3]-income,income]
    if drops is not None and not summary['totals'].get('candidate_drops'):
        columns.append('drop_value')
        values.append(drops)
    real=np.array([actual[ticks[i]][:len(columns)] for i in selected],float)
    sim_values=np.column_stack(values)[selected]
    def metrics(mask):
        return dict(windows=int(mask.sum()),observed=real[mask].mean(0).tolist(),
                    simulated=sim_values[mask].mean(0).tolist(),
                    mae=np.abs(real[mask]-sim_values[mask]).mean(0).tolist())
    waves=rows[selected,0].astype(int)
    return dict(columns=columns,seconds=5,verified_drops_only=True,
                **metrics(waves>0),wave={int(w):metrics(waves==w) for w in np.unique(waves)})


def latest_check(out,lib,name):
    """Offline diagnostic only. Never feed replay labels to the actor or ranker."""
    seeds=[3601+137*i for i in range(8)]
    ticks=[]
    rows,actions,actual,_=collect([name],5,ticks=ticks)
    sources=np.zeros((len(rows),len(SOURCES))) if hasattr(lib,'damage_sources') else None
    predictions=forecast(lib,rows,actions,seeds,sources=sources)
    samples=compare(rows,actual*5,None,predictions)
    report=dict(game=name,seconds=5,seeds=seeds,
                columns=['hp_lost','healed','kills','wallet'],samples=samples)
    info={}
    if sources is not None:
        complete=np.isfinite(actual).all(1)
        for w in np.unique(rows[complete,0]):
            mean=sources[complete&(rows[:,0]==w)].mean(0)
            samples[str(int(w))]['simulated_loss_by_source']=dict(zip(SOURCES,mean.tolist()))
    path=RUNS/name/'match-001/control-timing.jsonl'
    if path.exists() and hasattr(lib,'replay_commands'):
        from tools.launch.control_timing import samples as controls
        from tools.launch.streamer_motion import frame_commands,motion_error,summary,timed
        commands,truth=frame_commands(controls(path),ticks,300)
        mask=np.isfinite(actual).all(1)&np.isfinite(truth).all(1)
        if mask.any():
            r=rows[mask]
            moves=commands[mask]
            errors=motion_error(lib,r,actions[:,mask].copy(),moves,truth[mask])
            income=np.zeros(len(r))
            drops=np.zeros(len(r)) if hasattr(lib,'loose_materials') else None
            fitted=timed(lib,r,moves,seeds,income=income,drops=drops)
            if (path.parent/'combat-events.jsonl').is_file():
                try:
                    report['income_check']=check_income(path.parent,np.asarray(ticks)[mask],r,fitted,income,drops)
                except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                    # This optional measurement never affects the policy ranking.
                    report['income_check']=dict(unavailable=type(exc).__name__)
            report['timing']=summary(r,actual[mask]*5,predictions[mask],fitted,errors)
            info.update(replay_aligned=int(mask.sum()),position_error=errors.mean(0).tolist())
    atomic_json(out/'replay.json',report)
    if not samples:
        return {}
    stats=samples['all']
    return dict(replay_windows=stats['n'],replay_mae=stats['after']['mae'],**info)


def terminal(lib,rows,actions,name,seeds):
    """Replay up to the fatal tick, without extrapolating any post-death actions."""
    with (RUNS/name/'match-001/damage.jsonl').open() as stream:
        damage=list(map(json.loads,stream))
    if not damage or damage[-1]['health']>0:
        return None
    last=damage[-1]
    delta=rows[:,19]-last['after_left']
    eligible=np.flatnonzero((rows[:,0]==last['wave'])&(delta>0)&(delta<=len(actions)/sim.HZ))
    if not len(eligible):
        return None
    i=eligible[delta[eligible].argmax()]
    ticks=max(1,round(float(delta[i])*sim.HZ))
    outcome=[]
    for seed in seeds:
        worlds=sim.initialize(lib,rows[i:i+1],seed)
        for step in actions[:ticks,i:i+1]:
            lib.step_batch(worlds,1,step)
        outcome.append(sim.results(lib,worlds,ticks)[0])
    totals=np.mean(outcome,axis=0)
    actual=sum(d['lost'] for d in damage if d['wave']==last['wave'] and
               last['after_left']<=d['after_left']<rows[i,19])
    return dict(wave=last['wave'],ticks=ticks,hp=float(rows[i,5]),real_loss=actual,
                simulated_loss=float(totals[3]),deaths=sum(int(r[1]==0) for r in outcome),
                seeds=len(seeds))


def legacy_rates(rows,name):
    previous=rows.copy()
    # The 299-float reference used constant rates outside waves 11-13
    # and wave 14 hordes. The two versions share the same recorded starts.
    for w in RATES:
        if w not in (11,12,13,14):
            previous[rows[:,0]==w,12]=RATES[w]
    path=RUNS/name/'match-001/encounters.jsonl'
    if path.exists():
        with path.open() as f:
            for d in map(json.loads,f):
                if d['wave']==13 and 14 not in d.get('hordes',[]):
                    previous[rows[:,0]==14,12]=RATES[14]
    return previous


def trial(baseline,candidate,name,seconds,seeds):
    ticks=[]
    rows,actions,actual,_=collect([name],seconds,ticks=ticks)
    previous=rows
    limit=baseline.elite_kinds() if hasattr(baseline,'elite_kinds') else 9
    if limit==9 and np.any(rows[:,195]>0):
        # New elite classes can add off-screen enemies and earlier starts.
        # Rebuild the old view (including its speed lookup) and compare
        # only the same logged ticks.
        old_ticks=[]
        old=collect([name],seconds,ticks=old_ticks,elite_limit=limit)[0]
        lookup={tick:i for i,tick in enumerate(old_ticks)}
        keep=[i for i,t in enumerate(ticks) if t in lookup]
        previous=old[[lookup[ticks[i]] for i in keep]]
        rows,actions,actual=rows[keep],actions[:,keep].copy(),actual[keep]
    previous=reference_rows(baseline,previous,name)
    outcomes=dict(before=terminal(baseline,previous,actions,name,seeds),
                  after=terminal(candidate,rows,actions,name,seeds))
    return (rows,actual*seconds,forecast(baseline,previous,actions,seeds),
            forecast(candidate,rows,actions,seeds)),outcomes


def reference_rows(baseline,rows,name):
    from tools.launch.streamer_snapshot import HORDE,ROSTER
    if baseline.input_width==299:
        return legacy_rates(rows,name)
    if baseline.input_width<=ROSTER and rows.shape[1]>HORDE:
        previous=rows.copy()
        previous[(rows[:,0]==15)&(rows[:,HORDE]>0),12]=RATES[15]
        return previous
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('baseline',type=Path)
    p.add_argument('runs',nargs='+')
    p.add_argument('--seconds',type=int,choices=(1,5,10),default=5)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    baseline=sim.load(args.baseline)
    if baseline.input_width not in (299,1066,1068,1069,1086,1087,1088,1091):
        raise ValueError('Expected an archived elite simulator')
    lib=sim.build(args.out,streamer=True)
    seeds=[3601+137*i for i in range(8)]
    results=list(parallel(lambda n:trial(baseline,lib,n,args.seconds,seeds),args.runs,workers=4))
    results,endings=zip(*results)
    samples=compare(*(np.concatenate(group) for group in zip(*results)))
    report=dict(seconds=args.seconds,seeds=seeds,columns=['hp_lost','healed','kills','wallet'],
                baseline=str(args.baseline),before_sha=digest(args.baseline),
                after_sha=digest(args.out/'continuous.so'),samples=samples,
                endings=dict(zip(args.runs,endings)),
                games={n:compare(*v) for n,v in zip(args.runs,results)})
    report['paired_bootstrap']=uncertainty(report['games'])
    atomic_json(args.out/'replay.json',report)
    for group in ('all','damaged','unhurt','elite','ordinary','20'):
        if group in samples:
            s=samples[group]
            print(group,s['n'],'actual',np.round(s['real'],2))
            for version in ('before','after'):
                print(version,'mean',np.round(s[version]['mean'],2),'MAE',np.round(s[version]['mae'],2))


if __name__=='__main__':
    main()
