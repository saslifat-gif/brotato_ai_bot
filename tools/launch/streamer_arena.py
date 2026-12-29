"""Numerical Slingshot arena for Streamer, with income and moving attacks."""
from pathlib import Path
from tools.launch.streamer_parallel import WORKERS,parallel
import numpy as np
from tools.launch import bull_continuous as sim
from tools.launch.streamer_shop import CHAR
from tools.launch.streamer_snapshot import EFFECTS,HORDE,healing_at_exit,pack,slow_at_exit,tiers

RATES={1:1.4,2:1.5,3:2.6,4:2.9,5:3.8,6:4.1,7:4.7,8:3.2,9:8.15,
       10:6.2,11:9.,12:6.5,13:6.7,14:10.5,15:8.7,16:7.7,17:5.6,18:7.1,19:12.6,20:5.2}

# Ten-second arrival rates from recorded rosters. The combat reward scale
# stays fixed across the wave, including its busiest part.
ARRIVALS={(1,False):(1.3,1.5),
          (2,False):(1.,2.3,2.),
          (3,False):(1.5,3.6,2.9),
          (4,False):(1.9,3.8,3.1,3.6),
          (5,False):(2.9,3.7,4.9,4.4),
          (6,False):(1.7,4.1,4.2,5.9,7.6),
          (7,False):(3.2,4.7,4.6,5.2,5.1),
          (8,False):(1.2,1.9,3.3,4.3,4.6,4.5),
          (9,False):(6.,8.4,8.9,9.,8.7,8.3),
          (10,False):(3.8,4.4,5.9,8.5,9.3,9.9),
          (11,False):(1.7,2.8,5.1,6.2,6.4,6.3),
          (11,True):(3.5,6.4,8.9,10.8,10.4,10.1),
          (12,False):(4.4,5.3,3.7,7.3,7.0,6.9),
          (12,True):(6.2,9.,8.1,10.6,11.6,11.5),
          (13,False):(3.4,6.5,6.6,7.1,7.3,7.2),
          (14,False):(2.5,4.8,7.7,7.5,8.5,7.7),
          (15,False):(4.3,8.9,9.6,9.2,10.1,10.6),
          (15,True):(6.3,11.,15.3,23.5,36.,36.),
          (16,False):(3.4,5.8,6.3,9.4,8.,10.),
          (17,False):(1.7,2.9,3.4,4.4,7.7,9.9),
          (18,False):(3.2,5.,5.4,8.1,8.9,8.9),
          (19,False):(7.3,10.2,11.,12.1,12.8,13.6),
          (20,False):(1.5,4.5,5.1,3.7,5.2,5.2,5.2,5.2,5.2),
          (14,True):(4.,8.5,12.9,19.8,20.3,21.)}


def arrival_rate(wave,horde,left,seconds):
    rates=ARRIVALS.get((wave,horde))
    length=90 if wave==20 else min(60,15+wave*5)
    if not rates or not (0<seconds<=left<=length):
        return RATES[wave]
    start=length-left
    return sum(rate*max(0.,min(10*i+10,start+seconds)-max(10*i,start))
               for i,rate in enumerate(rates))/seconds


def encode(row,previous,immune):
    guns=row['weapons']
    if not guns or any(g['id']!='weapon_slingshot' for g in guns):
        raise ValueError('Unsupported weapon mix')
    # Treat the observed 39 vs 55 frame cooldown as a moving or stationary shot.
    moving=row['stats']['attack_speed']>=30
    factor=1 if moving else 1.4
    hit=np.mean([g['damage']*(1+g['crit_chance']) for g in guns])*factor
    shots=sum(60*factor/max(1,g['cooldown_duration']) for g in guns)
    r=sim.record(row,previous,immune,rates=RATES,shot=hit)
    if row['wave']>=10:
        # Match charging and shooting archetypes to the existing observation
        # vocabulary. The recorded enemies retain their actual health and hits.
        proxy={'horned_charger':1,'pursuer':2,'tentacle':3,'horned_bruiser':5,
               'junkie':4,'croc':4,'predator':4,'invoker':3}
        for i,e in enumerate(row['nearby'][:12]):
            if e['id'] in proxy:
                r[31+8*i]=proxy[e['id']]
    r[20:24]=(row['wallet'],sim.HZ/shots,np.mean([g['range'] for g in guns]),
              min(g['cooldown_remaining'] for g in guns)*sim.HZ/60)
    # Elite placement changes between games. Use the observed warning count.
    warning=int(bool(row.get('warnings')))
    return np.append(r,np.array([row['stats'].get('lifesteal',0),1,warning],np.float32))


def weapon_levels(shop):
    """Infer mean Slingshot tier only from an already completed store visit."""
    result={}
    for event in shop:
        if event['phase']!='shop' or event['actions'][event['selected_index']]['role']!='next_wave':
            continue
        guns=event['build']['weapons']
        if guns and all(g.get('base_id')=='weapon_slingshot' for g in guns):
            result[event['wave']['number']+1]=tuple(1+g['tier'] for g in guns)
    return result


def tiers_at_exit(shop):
    return {w:sum(t)/len(t) for w,t in weapon_levels(shop).items()}


def collect(names,seconds,*,ticks=None,elite_limit=None,only_wave=None):
    import json
    from tools.launch.streamer_shop import RUNS
    from tools.launch.streamer_elites import annotate
    from tools.launch.streamer_snapshot import PICKUP,healing_positions,pickup_at_exit
    names=list(names)
    sessions=iter(names)
    def enrich(combat,decisions):
        if elite_limit is None:
            annotate(combat,decisions)
        else:
            annotate(combat,decisions,limit=elite_limit)
        overlaps=RUNS/next(sessions)/'match-001/overlaps.jsonl'
        encounters=overlaps.with_name('encounters.jsonl')
        if encounters.exists():
            with encounters.open() as f:
                bags={e['wave']+1:(e.get('bag_after_wave') or 0,
                                    .25 if e['wave']+1 in e.get('hordes',()) else .50)
                      for e in map(json.loads,f)}
            for row in combat:
                if row['wave'] in bags:
                    # Estimate how much of the opening bag remains using
                    # only kills through this observation.
                    bank,rate=bags[row['wave']]
                    row['_bag']=max(0,bank-int(rate*(row.get('kills') or 0)))
        if overlaps.exists():
            with overlaps.open() as f:
                healing_positions(combat,map(json.loads,f))
    def with_elites(row,previous,immune):
        return pack(row,encode(row,previous,immune))
    rates=RATES if only_wave is None else {only_wave:RATES[only_wave]}
    data=sim.collect(names,seconds,character=CHAR,rates=rates,encode=with_elites,annotate=enrich,ticks=ticks)
    rows,_,_,groups=data
    for j,name in enumerate(names):
        path=RUNS/name/'match-001/encounters.jsonl'
        shop=path.with_name('shop.jsonl')
        if shop.exists():
            with shop.open() as f:
                events=list(map(json.loads,f))
                speed_effects=slow_at_exit(events)
                healing=healing_at_exit(events)
                pickup=pickup_at_exit(events)
                for w,levels in weapon_levels(events).items():
                    mask=(groups==j)&(rows[:,0]==w)
                    selection=rows[mask]
                    tiers(selection,levels)
                    selection[:,EFFECTS]=speed_effects.get(w,0)
                    selection[:,EFFECTS+2]=healing.get(w,0)
                    selection[:,PICKUP:PICKUP+2]=pickup.get(w,(0,0))
                    rows[mask]=selection
        if not path.exists():
            continue
        # Only use the schedule already visible at the previous shop.
        by_wave={r['wave']+1:r['hordes'] for r in map(json.loads,path.read_text().splitlines()) if 'hordes' in r}
        for i in np.flatnonzero(groups==j):
            w=int(rows[i,0])
            if w in by_wave:
                rows[i,12]=arrival_rate(w,w in by_wave[w],float(rows[i,19]),seconds)
                rows[i,HORDE]=w in by_wave[w]
    return data


OBJECTIVE='predictive_dodge_v4'
ESCAPE_METRICS=('damage_hits','contact_ticks','exit_checks','closed_050','closed_100',
                'closed_150','exposed_kills','exposed_damage_ratio')
ESCAPE_SWAPS=(.30,.45,.50,.65,.55,.45,.80)
DEFAULT_ESCAPE=.50
LINK_METRICS=('threat_damage_ratio','finished_damage_ratio','kill_drop_value','kill_pickups',
              'moving_income','exposed_moving_income','exposed_still_income','next_bag')
# Fractions of damage attributed to active attackers and finished victims,
# partial credit on drop, and the cost per exposed moving material.
DEFAULT_LINKS=(.25,.25,.15,.05)
LINK_SWAPS=((.40,.20,.10,.03),(.25,.45,.10,.05),DEFAULT_LINKS,
            (.20,.25,.25,.05),(.20,.35,.10,.08),(.30,.20,.05,.03),(.45,.25,.10,.06))


def linked_terms(measures,links=DEFAULT_LINKS):
    """Within-rollout credit only. No post-match fields enter observations."""
    threat,finish,advance,risk=links
    damage=measures[...,11]
    if measures.shape[-1]<20:
        return damage,0.,0.
    directed,completed,drops,collected,_,moving,still,_=np.moveaxis(measures[...,12:20],-1,0)
    damage=(1-threat-finish)*damage+threat*directed+finish*completed
    # A drop earns a fraction now and only its remainder on pickup.
    # The wallet already contains every collected material at full value.
    outstanding=advance*(drops-collected)
    exposure=risk*(moving+2*still)
    return damage,outstanding,exposure


def utility(measures,wave,seconds,reward=(.75,1.,.8),*,edge_cost=0.,shot_cost=0.,
            links=DEFAULT_LINKS,escape=DEFAULT_ESCAPE):
    attack,finish,cash=reward
    edge,alive,_,_,_,shot_hits,kills,wallet,_,income,_=np.moveaxis(measures[...,:11],-1,0)
    scale=seconds*max(1.5,RATES[wave])
    # Through wave 14 pay exclusively for offense, pickups and banked income.
    # Use the requested horizon so dying cannot inflate either rate.
    strike=kills/scale
    outstanding=exposure=0.
    if measures.shape[-1]>11:
        damage,outstanding,exposure=linked_terms(measures,links)
        if wave>=11 and measures.shape[-1]>=28:
            # Discount exposed offense in place. There is no independent
            # bonus for standing still, avoiding combat, or merely living.
            strike-=escape*measures[...,26]/scale
            fraction=measures[...,27]/np.maximum(measures[...,11],1e-8)
            damage=damage*(1-escape*np.minimum(1.,fraction))
        strike=.6*strike+.4*damage
    output=attack*strike+(1-attack)*(wallet-income+outstanding)/scale
    closing=max(0.,(wave-14)/6.)
    universal=(1-closing)*output+closing*finish*alive-edge_cost*edge-shot_cost*shot_hits
    if wave==20:
        # There is no further shop before the clear.
        cash=0.
    character=cash*(wallet+outstanding-exposure)/scale+(1-cash)*strike
    return .50*universal+.40*character


def projection():
    base=sim.basis()
    base[:18]*=3
    base[18:21]*=np.array([6,9,3])[:,None,None]
    base[21:]*=3
    # Learn the duration of a stop independently of motion persistence.
    extra=np.zeros((2,9,32))
    extra[0,0,6]=6
    extra[1,0,29:31]=30
    return np.concatenate([base,extra])


PROFILES=[(1.,.8,.2),(.95,1.,.6),(.8,1.,.95),(.55,1.2,.85),(.25,.8,1.),(.05,1.,.55)]


def plan(wave_ids,starts,generations,late_fit=(57600,60)):
    """Keep the full-game swaps and add a late-wave fit if examples exist."""
    for reward in PROFILES:
        yield reward,0.,0.,wave_ids,starts,generations
    late=[w for w in wave_ids if w>=11]
    if late:
        yield (.95,1.6,.30),0.,0.,late,*late_fit


def cell_seed(initial,offset):
    # reset() in native/bull_continuous.c maps i to (i * multiplier + seed)
    # mod 2^24. Start each profile exactly where its predecessor ended.
    return (initial+offset*0x9e3779b9)%2**32


def save_candidate(branch,source,model,delta,columns):
    """Store only the exact linear head update against a frozen full checkpoint."""
    from v4.practice.runtime import digest,weights
    if Path(source['path']).suffix!='.zip' or weights(model)!=source['weights']:
        raise ValueError('A candidate needs the matching full base policy')
    path=branch/'head.npz'
    sim.apply_delta(model,delta,columns=columns)
    with path.open('xb') as f:
        np.savez(f,delta=delta,columns=np.asarray(columns,dtype=np.int32))
    return dict(path=str(path),sha256=digest(path),weights=weights(model),
                base={k:source[k] for k in ('path','sha256','weights')})


def load_candidate(c):
    from tools.launch.bull_cycle import load_temporal_checkpoint
    from v4.practice.runtime import digest,weights
    path=Path(c['path'])
    if digest(path)!=c['sha256']:
        raise ValueError('Checkpoint changed')
    if path.suffix=='.npz':
        if Path(c['base']['path']).suffix!='.zip':
            raise ValueError('Expected a single full base checkpoint')
        model=load_candidate(c['base'])
        with np.load(path,allow_pickle=False) as archive:
            columns=archive['columns'].tolist()
            delta=archive['delta']
        if columns not in (sim.COLS,sim.STREAMER_COLS) or delta.shape!=(9,32) or not np.isfinite(delta).all():
            raise ValueError('Invalid movement update')
        sim.apply_delta(model,delta,columns=columns)
    else:
        model=load_temporal_checkpoint(path,device='cpu')
    if weights(model)!=c['weights']:
        raise ValueError('Saved model did not reproduce the trained policy')
    return model


def full_checkpoint(choice,out):
    from v4.practice.runtime import digest
    if Path(choice['path']).suffix=='.zip':
        return choice
    model=load_candidate(choice)
    path=out/'selected.zip'
    model.save(path)
    selected={k:v for k,v in choice.items() if k!='base'}
    selected.update(path=str(path),sha256=digest(path),trained_from=choice['path'])
    load_candidate(selected)
    return selected


def fit_profiles(out,names,state,write,t,starts=320000,generations=80,late_fit=(57600,60)):
    import json,time,torch,zlib
    from tools.launch.bull_cycle import train_one,load_temporal_checkpoint
    from v4.practice.runtime import atomic_json,digest,weights
    from tools.launch.streamer_shop import BASE
    torch.set_num_threads(1)
    source=json.loads((BASE/'best.json').read_bytes())
    assert digest(Path(source['path']))==source['sha256']
    if (out/'prepared.npz').exists():
        with np.load(out/'prepared.npz') as archive:
            rows=archive['rows']
            teacher=(archive['prior'],json.loads((out/'distill.json').read_bytes()))
        # Archived binaries predate exit accounting. Reuse the saved inputs
        # and leave the original library untouched for historical replays.
        build_dir=out/OBJECTIVE
        build_dir.mkdir(exist_ok=True)
        lib=sim.build(build_dir,streamer=True)
    else:
        lib=sim.build(out,streamer=True)
        # The last two splits (latest game and pressure game) are excluded
        # before dispatch. Concatenate in the original order for replay.
        rows=np.concatenate(list(parallel(lambda name:collect([name],5)[0],names[:-1])))
        model=load_temporal_checkpoint(Path(source['path']),device='cpu')
        teacher=sim.distill(lib,rows,model,separate_paths=True)
    if lib.metric_width!=12+len(LINK_METRICS)+len(ESCAPE_METRICS):
        raise ValueError('Missing training metrics for predictive dodging')
    rows=sim.native_rows(lib,rows)
    wave_ids=sorted({int(r[0]) for r in rows})
    profiles=list(plan(wave_ids,starts,generations,late_fit))
    target=sum(p[4] for p in profiles)
    if target>2**24:
        raise ValueError('Too many distinct player cells')
    seen=np.zeros(2**24,dtype=bool)
    initial=zlib.crc32(out.name.encode())
    state.update(profiles=len(profiles),workers=WORKERS,objective=OBJECTIVE,target=target)
    candidates=[source]
    completed=0
    fit_start=time.monotonic()
    for index,(reward,edge_cost,shot_cost,waves,count,steps) in enumerate(profiles):
        links=LINK_SWAPS[index]
        escape=ESCAPE_SWAPS[index]
        branch=out/f'fit-{index:02d}'
        branch.mkdir()
        model=load_temporal_checkpoint(Path(source['path']),device='cpu')
        if weights(model)!=source['weights']:
            raise ValueError('Movement source weights changed')
        from functools import partial
        state.update(edge_cost=edge_cost,shot_cost=shot_cost,escape_weight=escape,waves=f'{min(waves)} 至 {max(waves)}')
        pool=rows
        actor=teacher
        basis=projection()
        if sim.actor_columns(lib)==sim.STREAMER_COLS:
            # Learn radial and lateral responses to warning centers from outcomes.
            basis[10:12]*=(0.,3.,0.,6.,0.,12.,16.)[index]
        if waves!=wave_ids:
            pool=rows[rows[:,0]>=11].copy()
            if pool.shape[1]>=219 and (pool[:,195]>0).any():
                pool=pool[pool[:,195]>0]
                waves=sorted({int(w) for w in pool[:,0]})
                state.update(elite_fit=count,elite_examples=len(pool),
                             waves=', '.join(map(str,waves)))
            actor=sim.distill(lib,pool,model,separate_paths=True)
            basis[18]*=7
        def callback(stats,income):
            rate=(completed+stats['starts'])/max(.001,time.monotonic()-fit_start)
            state.update(stats,phase='fit',index=index+1,episodes=completed+stats['starts'],starts_per_s=rate,
                         income=income,progress=.02+.72*(index+stats['generation']/steps)/len(profiles))
            write()
        seed=cell_seed(initial,completed)
        batch=count//(40*steps)
        parts=next((n for n in (5,4,3,2) if batch%n==0 and batch//n>=40),1)
        info=train_one(lib,model,pool,branch,seed,count,steps,
            reward=reward,teacher=actor,wave_ids=waves,
            objective=partial(utility,edge_cost=edge_cost,shot_cost=shot_cost,links=links,escape=escape),
            reference=utility,extra_metrics=LINK_METRICS+ESCAPE_METRICS,
            projection=basis,callback=callback,save=False,workers=WORKERS,seen_cells=seen,partitions=parts)
        delta=np.einsum('j,jkl->kl',np.asarray(info['theta']),basis)
        item=save_candidate(branch,source,model,delta,sim.actor_columns(lib))
        item.update(reward_parameters=reward,link_weights=links,escape_weight=escape,
                    edge_cost=edge_cost,shot_cost=shot_cost,training_waves=waves,objective=OBJECTIVE)
        atomic_json(branch/'metrics.json',dict(info,checkpoint=item,
                    elite_rows=int((pool[:,195]>0).sum()) if pool.shape[1]>=219 else 0,rows=len(pool)))
        candidates.append(item)
        completed+=count
        state.update(completed=index+1,unique_starts=int(np.count_nonzero(seen)))
        write()
    seconds=time.monotonic()-fit_start
    atomic_json(out/'throughput.json',dict(objective=OBJECTIVE,workers=WORKERS,seed=initial,
                starts=completed,distinct_cells=state['unique_starts'],wall_s=seconds,starts_per_s=completed/seconds))
    atomic_json(out/'candidates.json',candidates)
    return lib,candidates


def previous_contenders(directory,source):
    """Give the strongest unused overall and late-wave fits one more held-out game."""
    import json
    result=directory/'comparison.json'
    if not result.is_file():
        return []
    study=json.loads(result.read_bytes())
    entries=study.get('rankings',[])
    # The first late-wave comparison was recorded separately.
    if not entries and (directory/'additional.json').is_file():
        entries=json.loads((directory/'additional.json').read_bytes())
    entries=[x for x in entries if x['checkpoint']['weights']!=source['weights']
             and Path(x['checkpoint']['path']).parent.parent.resolve()==directory.resolve()]
    if not entries:
        return []
    selected=[]
    for split,metric in [('all','utility'),('late','utility')]:
        eligible=[x for x in entries if x['results'].get(split)]
        if eligible:
            def score(entry):
                stats=entry['results'][split]
                return stats[metric] if metric in stats else stats['survival']
            item=max(eligible,key=score)['checkpoint']
            if item not in selected:
                selected.append(item)
    return selected


def select_pressure_game(history):
    """Reserve a previous deep game, keeping another for fitting."""
    deep=sorted((wave,n) for n,wave in history if wave>=13)
    if len(deep)<2:
        return None
    # Never exclude the only recorded final fight from all future training.
    if deep[-1][0]==20 and deep[-2][0]<20:
        return deep[-2][1]
    return deep[-1][1]


def comparison_rows(latest,pressure):
    """The latest result gets at least 70% of the evaluation starts."""
    extra=[]
    if pressure:
        late=collect([pressure],10)[0]
        late=late[late[:,0]>=11]
        if len(late):
            limit=min(len(late),72,len(latest)*3//7)
            extra=late[np.linspace(0,len(late)-1,limit,dtype=int)]
    limit=min(len(latest),240-len(extra))
    current=latest[np.linspace(0,len(latest)-1,limit,dtype=int)]
    return (np.concatenate((current,extra)) if len(extra) else current),limit


def add_contact_trials(stats,trials,case_count):
    """Limit the influence of rare pre-hit starts, even with repeated seeds."""
    if not case_count:
        return stats
    short=np.asarray(trials).reshape(-1,5)
    fraction=min(.20,.01*case_count)
    mean=float(np.mean(short[:,0]))
    return dict(stats,ordinary=stats['utility'],contact_score=mean,contact_weight=fraction,
                contact_cases=case_count,contact_trials=len(short),unhurt=float(np.mean(short[:,1])),
                utility=(1-fraction)*stats['utility']+fraction*mean)


def compare(out,names,state,write,t,lib,candidates,pressure=None):
    import time
    from tools.launch.bull_continuous_eval import trial
    from tools.launch.streamer_shop import BASE
    from tools.launch.streamer_warnings import examples,sweep_rewards
    from v4.practice.runtime import atomic_json
    hold,fresh_count=comparison_rows(collect(names[-1:],10)[0],pressure)
    incidents=[x for n in (names[-1],pressure) if n for x in examples(n,contacts=True) if x[0][0]>=15]
    def short(model,seed):
        if not incidents:
            return []
        # Two copies draw different environmental perturbations, shared across actors.
        return sweep_rewards(lib,model,incidents*2,[(0,0)],300000+seed)[0]
    state.update(waves=f'{int(min(hold[:,0]))} 至 {int(max(hold[:,0]))}')
    def assess(model,seed):
        vals=trial(lib,model,hold,10,seed,pause=0.)
        scores=np.zeros(len(hold))
        for w in np.unique(hold[:,0]):
            mask=hold[:,0]==w
            scores[mask]=utility(vals[mask],int(w),10)
        vals[:,0]=scores
        return vals
    def report(vals):
        fields=[(0,'utility'),(1,'survival'),(2,'hp'),(5,'shot_hits'),(6,'kills'),(7,'wallet'),(9,'income'),(11,'damage_ratio')]
        fields.extend(enumerate(LINK_METRICS+ESCAPE_METRICS,12))
        return {k:float(np.mean(vals[:,i])) for i,k in fields if i<vals.shape[1]}
    for key in ('utility','survival','hp','kills','wallet','income','shot_cost','edge_cost','damage_ratio'):
        state.pop(key,None)
    # Keep about 56 full actor evaluations. A single seed overturned the
    # ranking when challenged on fresh seeds in the first wave 14 replay.
    candidates=candidates+previous_contenders(BASE/names[-2],candidates[0])
    repeats=3
    checks=max(2,(56-repeats*len(candidates))//2)
    state.update(phase='test',progress=.74,models_count=len(candidates))
    write()
    ranked=[]
    rankings=[]
    seed=45071+len(names)*67
    models=[load_candidate(c) for c in candidates]
    def evaluate(job):
        j,rseed=job
        return assess(models[j],rseed),short(models[j],rseed)
    jobs=[(j,seed+k) for j in range(len(candidates)) for k in range(repeats)]
    screening=parallel(evaluate,jobs)
    for j,c in enumerate(candidates):
        samples=[]
        hazards=[]
        for k in range(repeats):
            sample,hazard=next(screening)
            samples.append(sample)
            hazards.append(hazard)
            state.update(progress=.74+.12*(j+(k+1)/repeats)/len(candidates))
            write()
        samples=np.stack(samples)
        trial_result=add_contact_trials(report(samples.reshape(-1,samples.shape[-1])),hazards,len(incidents))
        late=samples[:,hold[:,0]>=11]
        rankings.append(dict(checkpoint=c,results=dict(all=trial_result,
            late=report(late.reshape(-1,late.shape[-1])) if late.size else None)))
        print('Validation',j,trial_result,flush=True)
        ranked.append(trial_result)
        top=max(ranked,key=lambda x:x['utility'])
        state.update(top,progress=.74+.12*(j+1)/len(candidates),tested=j+1,
                     relative=top['utility']/ranked[0]['utility']-1.)
        write()
    screening.close()
    best=max(range(1,len(ranked)),key=lambda j:ranked[j]['utility'])
    state.update(phase='check')
    write()
    before,after=[],[]
    prior_hazards,trained_hazards=[],[]
    # Fresh weather and action samples for confirmation. Repeated initial frames
    # within the same held-out game are correlated, so report paired means only.
    jobs=[(j,seed+10000+i) for i in range(checks) for j in (0,best)]
    confirmation=parallel(evaluate,jobs)
    for repeat in range(checks):
        for values,hazards in ((before,prior_hazards),(after,trained_hazards)):
            sample,hazard=next(confirmation)
            values.append(sample)
            hazards.append(hazard)
        base=add_contact_trials(report(np.concatenate(before)),prior_hazards,len(incidents))
        test=add_contact_trials(report(np.concatenate(after)),trained_hazards,len(incidents))
        relative=test['utility']/base['utility']-1.
        state.update(test,relative=relative,pairs=len(hold)*len(before),progress=min(.98,.86+.12*(repeat+1)/checks))
        write()
        print('Paired',len(hold)*len(before),base,test,flush=True)
        if repeat>=1 and time.monotonic()-t>=201:
            break
    confirmation.close()
    recent_before=report(np.concatenate([a[:fresh_count] for a in before]))
    recent_after=report(np.concatenate([a[:fresh_count] for a in after]))
    promoted=test['utility']>base['utility']
    choice=full_checkpoint(candidates[best if promoted else 0],out)
    measure=dict(parent=names[-1],objective=OBJECTIVE,train=[n for n in names[:-1] if n!=pressure],held_out=names[-1],profiles=ranked,
                 pressure_game=pressure,pressure_frames=len(hold)-fresh_count,recent_frames=fresh_count,
                 recent_before=recent_before,recent_after=recent_after,
                 screening_repeats=repeats,rankings=rankings,screening_seed=seed,
                 repeat_count=len(before),frames=len(hold),pairs=len(hold)*len(before),
                 before=base,after=test,relative=relative,promoted=promoted,chosen=choice)
    atomic_json(out/'comparison.json',measure)
    atomic_json(BASE/'best.json',choice)
    from tools.launch.streamer_income import fit_income
    import json
    previous=json.loads((BASE/'play.json').read_bytes())
    state.update(test if promoted else base,relative=relative if promoted else 0.)
    fit_income(out,[n for n in names if n!=pressure],lib,choice,previous,hold,incidents,state,write)
    if hasattr(lib,'campaign_start'):
        try:
            from tools.launch.streamer_campaign import report_window
            report_window(out,lib,names,state,write,prior=previous)
        except Exception:
            # A missing route must not replace an already validated checkpoint.
            import traceback
            traceback.print_exc()
            state.pop('campaign_wave',None)
            state.update(campaign_unavailable=True,waves='1 至 8')
    state.update(phase='ready',progress=1.)
    write()
    print('Selected',choice,flush=True)


def train_window(out,names,state,write,t):
    # At 16 workers use six 1.6M attacks and 400k late-wave starts per pass.
    import json
    from tools.launch.streamer_shop import RUNS
    history=[(n,json.loads((RUNS/n/'verified-game.json').read_bytes())['wave']) for n in names[:-1]]
    pressure=select_pressure_game(history) if not (out/'prepared.npz').exists() else None
    batch=min(500,max(44,WORKERS*500//16))
    training=[n for n in names if n!=pressure]
    lib,candidates=fit_profiles(out,training,state,write,t,starts=40*80*batch,
                                late_fit=(40*80*(batch//4),80))
    from tools.launch.streamer_replay import latest_check
    state.update(latest_check(out,lib,names[-1]))
    write()
    from tools.launch.streamer_warnings import fit_sweeps
    extra=fit_sweeps(out,training[:-1],lib,candidates[0],state,write)
    if extra is not None:
        candidates.append(extra)
    compare(out,names,state,write,t,lib,candidates,pressure=pressure)
