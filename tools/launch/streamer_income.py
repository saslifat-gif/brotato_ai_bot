"""Compare stationary payments and shop reserves across eight consecutive waves."""
import json
from pathlib import Path

import numpy as np

from tools.launch.streamer_arena import DEFAULT_LINKS,encode,linked_terms,load_candidate,sim,weapon_levels
from tools.launch.streamer_snapshot import BAG,EFFECTS,PICKUP,healing_at_exit,pack,pickup_at_exit,slow_at_exit,tiers
from tools.launch.streamer_parallel import parallel
from tools.launch.streamer_shop import BASE,RUNS
from v4.practice.runtime import atomic_json,digest,weights

WAVES=8
# Existing actor channels for remaining time, wave, balance and previous stop.
COLS=[5,6,7,16]
PLAIN=(0.,0.,0.,0.)
FIRST=(27.,-54.,0.,14.)
PROFILES=(FIRST,(23.,-46.,10.,6.),(30.,-58.,10.,9.),(27.,-54.,26.,12.),
          (23.,-50.,35.,14.),(32.,-65.,0.,16.),PLAIN,
          (20.,-52.,25.,8.),(22.,-56.,40.,10.),(28.,-64.,45.,14.),
          (32.,-71.,30.,12.),(22.,-52.,15.,18.))


def sequence(name):
    """Use only starts and recorded net withdrawals between consecutive waves."""
    match=RUNS/name/'match-001'
    groups=[[] for _ in range(WAVES+1)]
    with (match/'combat.jsonl').open() as f:
        for row in map(json.loads,f):
            if 1<=row['wave']<=len(groups):
                groups[row['wave']-1].append(row)
    if any(not g for g in groups):
        return None
    with (match/'shop.jsonl').open() as f:
        events=list(map(json.loads,f))
        levels=weapon_levels(events)
        effects=slow_at_exit(events)
        healing=healing_at_exit(events)
        pickup=pickup_at_exit(events)
    starts=[]
    costs=[]
    targets=[]
    protected=[]
    for j,g in enumerate(groups[:-1]):
        opening=g[0]
        if min(60,20+5*j)-opening['left']>1.5 or g[-1]['left']>2:
            return None
        r=pack(opening,encode(opening,0,0))
        tiers(r,levels.get(j+1,(1,)))
        r[EFFECTS]=effects.get(j+1,0)
        r[EFFECTS+2]=healing.get(j+1,0)
        r[PICKUP:PICKUP+2]=pickup.get(j+1,(0,0))
        starts.append(r)
        following=groups[j+1][0]
        costs.append(g[-1]['wallet']-following['wallet'])
        targets.append(following['wallet'])
        protected.append(len(opening['weapons'])==6 and 4<=j<=6)
    return np.stack(starts),np.array(costs),np.array(targets),np.array(protected)


def batches(names,repeats=1):
    rows=[sequence(n) for n in names]
    if not rows or any(r is None for r in rows):
        raise ValueError('Expected complete opening waves')
    return tuple(np.stack(values) for values in zip(*(rows*repeats)))


def settle(cash,earnings,costs,target,protected,caps,deferred):
    """Defer purchases to keep the reserve, then charge them at the next shop."""
    available=cash+earnings
    after=available-costs-deferred
    reserve=np.where(protected,np.minimum(caps,np.maximum(0,available)),0)
    # Extra spend above the ceiling gets no assumed combat improvement.
    # Missing funds persist as a liability and never earn interest.
    balance=np.maximum(reserve,np.minimum(after,np.maximum(target,reserve)))
    return balance,np.maximum(0.,balance-after)


def episode(lib,model,rows,params,seed,ticks,balances=None,deferred=None,bags=None):
    """Paired full-actor rollouts with common spawn and action randomness."""
    n=len(rows)
    k=len(params)
    starts=[]
    for i in range(k):
        r=rows.copy()
        if bags is not None:
            r[:,BAG]=bags[i]
        if balances is not None:
            original=r[:,20].copy()
            r[:,20]=np.maximum(0,balances[i])
            r[:,7]=np.maximum(140,r[:,7]-4.5*(r[:,20]//30-original//30))
            r[:,11]*=np.maximum(.1,1.-(r[:,20]//15-original//15)*.007)
            # Sensitivity assumption for missed purchases, 10% less damage
            # for each 100 unpaid materials, capped at half the damage.
            r[:,11]*=np.maximum(.5,1.-.001*deferred[i])
        starts.append(sim.initialize(lib,r,seed))
    worlds=np.concatenate(starts)
    rng=np.random.default_rng(seed)
    params=np.asarray(params,dtype=np.float32)
    for _ in range(ticks):
        obs=sim.observe(lib,worlds)
        pred=sim.policy_eval(model,obs).reshape(k,n,9)
        x=obs[:,COLS].reshape(k,n,len(COLS))
        pred[:,:,0]+=np.einsum('knp,kp->kn',x,params)
        actions=(pred+rng.gumbel(size=(n,9))).argmax(-1).astype(np.int32).ravel()
        lib.step_batch(worlds,k*n,actions)
    return sim.results(lib,worlds,ticks).reshape(k,n,-1)


def chains(lib,model,data,choices,seed,tick):
    starts,costs,targets,protected=data
    params,caps=zip(*choices)
    cash=np.repeat(starts[None,:,0,20],len(choices),axis=0)
    deferred=np.zeros_like(cash)
    alive=np.ones_like(cash)
    income,materials,kills,harm,debt,damage,exposure,raw_damage=[np.zeros_like(cash) for _ in range(8)]
    bags=None
    outstanding=np.zeros_like(cash)
    lived=np.zeros_like(cash)
    reports=[]
    for j in range(WAVES):
        v=episode(lib,model,starts[:,j],params,seed+j,(20+5*j)*sim.HZ,cash,deferred,bags)
        income+=alive*v[:,:,9]
        materials+=alive*v[:,:,7]
        kills+=alive*v[:,:,6]
        if v.shape[-1]>11:
            directed,delayed,risk=linked_terms(v)
            raw_damage+=alive*v[:,:,11]
            damage+=alive*directed
            exposure+=alive*risk
            # Replace the prior estimate at the next wave. A material
            # carried into the bag can later enter the wallet only once.
            outstanding=alive*v[:,:,1]*delayed
        if v.shape[-1]>=20:
            bags=v[:,:,19]
        harm+=alive*v[:,:,3]/np.maximum(1,starts[:,j,6])
        cash,deferred=settle(cash,v[:,:,7],costs[:,j],targets[:,j],protected[:,j],np.array(caps)[:,None],deferred)
        debt=np.maximum(debt,alive*np.maximum(deferred,-cash))
        alive*=v[:,:,1]
        lived+=alive
        # Wallet already includes stationary income. Count it once. Price missed
        # spending at the end and the largest uncovered bill along the way.
        tied=np.maximum(0,cash-targets[:,j])*alive
        value=materials-debt-.5*tied
        # No early survival or damage reward. Death simply ends the stream
        # of attainable earnings and kills, as it does in the game.
        strike=kills/900
        if v.shape[-1]>11:
            strike=.6*strike+.4*damage/WAVES
        universal=.75*strike+.25*(materials-income+outstanding)/400
        character=.8*(value+outstanding-exposure)/400+.2*strike
        metrics=dict(score=.50*universal+.40*character,survival=alive,
                     cleared=lived,materials=materials,income=income,kills=kills,
                     hurt=harm,shortfall=debt,tied=tied)
        if v.shape[-1]>11:
            metrics['damage_ratio']=raw_damage/(j+1)
            metrics['credited_damage_ratio']=damage/(j+1)
            metrics['exposure_cost']=exposure
            metrics['pending_credit']=outstanding
        reports=[{key:float(val[i].mean()) for key,val in metrics.items()} for i in range(len(choices))]
        tick(j+1,reports)
    return reports


def apply(model,params):
    """Freeze the fitted linear update in the normal action head."""
    import torch
    with torch.no_grad():
        head=model.policy.action_net
        if head.in_features!=sim.OBS+9 or len(params)!=len(COLS) or not np.isfinite(params).all():
            raise ValueError('Unexpected income fit')
        head.weight[0,[9+c for c in COLS]]+=torch.as_tensor(params,dtype=head.weight.dtype)


def choose(scores,reference=0):
    baseline=scores[reference]
    valid=[i for i,s in enumerate(scores) if s['score']>baseline['score']]
    return max(valid,key=lambda i:scores[i]['score'],default=reference)


def available(names):
    result=[]
    for n in reversed(names):
        if sequence(n) is not None:
            result.append(n)
        if len(result)==7:
            break
    return result


def add_warning_fit(model,coefficients):
    """Apply radial coefficients learned for the four nearest logged indicators."""
    import torch
    from tools.launch.streamer_warnings import DIRECTIONS
    with torch.no_grad():
        head=model.policy.action_net
        for slot,value in enumerate(coefficients):
            start=9+733+10*slot
            head.weight[:,start:start+2]+=torch.as_tensor(value*DIRECTIONS,dtype=head.weight.dtype)


def fit_income(out,names,lib,base,previous,hold,incidents,state,write):
    """Choose one joint movement adjustment and reserve using held-out games."""
    from tools.launch.bull_continuous_eval import trial
    from tools.launch.streamer_warnings import sweep_rewards,fit_grouped
    runs=available(names)
    if len(runs)<6:
        raise ValueError('Need six complete Streamer openings')
    held,train=runs[:3],runs[3:]
    source=load_candidate(base)
    prior=load_candidate(previous)
    spec=json.loads((BASE/'shop-active.json').read_bytes())
    path=Path(spec['path'])
    if digest(path)!=spec['sha256']:
        raise ValueError('Shop policy changed before the joint comparison')
    shop=json.loads(path.read_bytes())
    comparison=shop['validation']
    state.update(shop_structures=comparison.get('structures',0))
    old_cap=previous.get('reserve',50)
    grid=[(delta,cap) for delta in PROFILES for cap in (50,100,210)]
    anchor=(tuple(previous.get('income_head',FIRST)),old_cap)
    if anchor not in grid:
        grid.append(anchor)
    state.update(phase='income',sequences=len(grid),linked_wave=0,linked_stage='train',
                 waves='1 至 8',progress=.76)
    write()
    seed=702110+len(names)*217
    training=batches(train)
    def train_chunk(start):
        return chains(lib,source,training,grid[start:start+3],seed,lambda *_:None)
    scores=[]
    for part in parallel(train_chunk,range(0,len(grid),3)):
        scores.extend(part)
        top=scores[choose(scores)]
        state.update(progress=.76+.11*len(scores)/len(grid),linked_wave=WAVES,
                     linked_cash=top['materials'],linked_income=top['income'],
                     linked_alive=top['survival'],linked_done=len(scores))
        write()
    best=choose(scores,grid.index(anchor))
    delta,cap=grid[best]
    data=batches(held,2)
    state.update(linked_stage='test',progress=.87)
    write()
    actors=[(source,PLAIN,50),(source,delta,cap),(prior,PLAIN,old_cap)]
    def validate_opening(i):
        model,params,reserve=actors[i]
        return chains(lib,model,data,[(params,reserve)],seed+1000,lambda *_:None)[0]
    plain,proposed,incumbent=parallel(validate_opening,range(len(actors)))
    apply(source,delta)
    state.update(linked_stage='late',progress=.96)
    write()
    late=hold[hold[:,0]>=9]
    if not len(late):
        raise ValueError('No late-wave comparison')
    def challenge(model):
        trials=np.concatenate(list(parallel(lambda i:trial(lib,model,late,10,seed+2000+i,pause=0.),range(4))))
        contacts=None
        if incidents:
            short=sweep_rewards(lib,model,incidents*16,[(0,0)],seed+3000)[0]
            contacts=float(np.mean(short[:,1]))
        from tools.launch.streamer_arena import utility
        waves=np.tile(late[:,0],len(trials)//len(late))
        scores=np.empty(len(trials))
        for wave in np.unique(waves):
            mask=waves==wave
            scores[mask]=utility(trials[mask],int(wave),10)
        return dict(trials=len(trials),survival=float(np.mean(trials[:,1])),score=float(scores.mean()),
                    damage_ratio=float(trials[:,11].mean()) if trials.shape[1]>11 else None,
                    kills=float(np.mean(trials[:,6])),wallet=float(np.mean(trials[:,7])),unhurt=contacts)
    before=challenge(prior)
    after=challenge(source)
    same=weights(source)==weights(prior)
    # Opening purchasing power and damage output lead. The same full actors
    # compete on later waves with no hard veto on life or missed hits.
    old_score=.65*incumbent['score']+.35*before['score']
    new_score=.65*proposed['score']+.35*after['score']
    accepted=new_score>old_score
    choice=previous
    if accepted:
        if not same:
            archive=out/'ability.zip'
            source.save(archive)
            choice=dict(path=str(archive),sha256=digest(archive),weights=weights(source))
            load_candidate(choice)
        choice=dict(choice,income_head=delta,reserve=cap,ordinary=base['weights'],objective=state['objective'],
                    reward_parameters=dict(universal=.50,character=.40,materials=.8,attack=.2,
                                           attack_kills=.6,attack_damage=.4,link_weights=DEFAULT_LINKS))
    test=after if accepted else before
    # Train on past fights only. Latest and pressure games supply the checks.
    # The four indicator columns are zero on the linked opening simulations.
    fit=None
    if incidents and not choice.get('indicator_fit'):
        proposal=load_candidate(choice)
        fit=fit_grouped(proposal,lib,names[:-1])
    if fit and fit['best']:
        fitted=fit['params']
        atomic_json(out/'group-fit.json',fit)
        add_warning_fit(proposal,fitted)
        control=load_candidate(choice)
        fresh=challenge(proposal)
        def brief(model):
            v=sweep_rewards(lib,model,incidents*12,[(0,0)],seed+5000)[0]
            return dict(score=float(np.mean(v[:,0])),unhurt=float(np.mean(v[:,1])))
        left,right=brief(control),brief(proposal)
        gained=(.8*fresh['score']+.2*right['score']>.8*test['score']+.2*left['score'])
        atomic_json(out/'indicators.json',dict(parent=choice,coefficients=fitted,
                    before=test,after=fresh,check_before=left,check_after=right,promoted=gained))
        if gained:
            archive=out/'indicators.zip'
            proposal.save(archive)
            choice=dict(choice,path=str(archive),sha256=digest(archive),weights=weights(proposal),
                        indicator_fit=fitted)
            load_candidate(choice)
            test=fresh
            state.update(warning_improved=True)
    final_score=.65*(proposed if accepted else incumbent)['score']+.35*test['score']
    report=dict(train=train,held_out=held,seed=seed,repeats=2,profiles=grid,training=scores,final_score=final_score,
                objective=state['objective'],old_score=old_score,new_score=new_score,
                top=best,ordinary=base,plain=plain,incumbent=incumbent,proposed=proposed,
                before=before,after=after,promoted=accepted,chosen=choice,
                indicator_promoted=state.get('warning_improved',False),deployed_test=test)
    atomic_json(out/'income.json',report)
    reserve=cap if accepted else old_cap
    if reserve!=shop.get('opening_reserve',shop['budget']['cap']):
        combined=out/'shop-with-reserve.json'
        atomic_json(combined,dict(shop,opening_reserve=reserve))
        atomic_json(BASE/'shop-active.json',dict(path=str(combined),sha256=digest(combined)))
    atomic_json(BASE/'play.json',choice)
    picked=proposed if accepted else incumbent
    state.update(linked_stage='ready',linked_wave=8,linked_income=picked['income'],
                 linked_cash=picked['materials'],linked_alive=picked['survival'],reserve=reserve,
                 late_checked=test['survival'],late_count=test['trials'],linked_improved=accepted,
                 linked_baseline=plain['income'],linked_reference=plain['materials'])
    print('Stationary income',picked,'reserve',reserve,'promoted',accepted,flush=True)
