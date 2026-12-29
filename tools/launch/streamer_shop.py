"""Fit a small shop value model on completed, verified Streamer Slingshot games."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from brotato_ai.ui.roster import RosterBuild
from brotato_ai.ui import build_guides
from brotato_ai.ui.smg_survival import stat_changes
from v4.d5_menu import D5Menu
from v4.practice.runtime import atomic_json, digest
from tools.launch.streamer_compute import gpu_targets,draws,mean_reward
from v4.streamer_shop import CHAR, BURST_FEATURES as FEATURES, features, score, validate, later_build, value_structure

BASE=Path('models/arena/streamer')
RUNS=Path('models/live-linux')


def games():
    found=[]
    for session in sorted(RUNS.glob('20*-*')):
        p=session/'verified-game.json'
        if not p.is_file():
            continue
        g=json.loads(p.read_bytes())
        if (g['character']!=CHAR or g['danger']!=5 or g['origin']!='20261227-160231-hm6esno1'
                or g['result'] not in ('death','victory') or g['session']!=session.name):
            continue
        path=session/'match-001/shop.jsonl'
        if path.is_file() and path.stat().st_size:
            with path.open() as f:
                b=json.loads(next(f))['build']
            if any(x['id'].startswith('weapon_slingshot') for x in b['weapons']):
                found.append(session.name)
    return found


def screens(name,cap=834):
    m=RUNS/name/'match-001'
    menu=D5Menu(None,m,character=CHAR,difficulty=5,new_profile=True)
    seen=set()
    rerolls=Counter()
    with (m/'shop.jsonl').open() as f:
        for row in map(json.loads,f):
            stage=row['phase']
            if stage not in ('shop','upgrade') or row['wave']['number']>19:
                continue
            b=row['build']
            menu.sync_live_stats(row)
            w=row['wave']['number']
            build=RosterBuild.from_state(CHAR,w,menu.stats.copy(),Counter(i['id'] for i in b['items']),menu.hp,b)
            if 4<=len(build.weapons)<=6 and all(g.startswith('weapon_slingshot') for g in build.weapons):
                build.streamer_reserve_cap=cap
            cash=row['counters']['materials'] if stage=='shop' else None
            choices=[]
            rolls=rerolls[w]
            if stage=='shop':
                selected=row['actions'][row['selected_index']]
                if selected['role']=='reroll':
                    rerolls[w]+=1
                # A weapon order or a full-slot promotion already owns this
                # screen. Neither model may spend that money on an item.
                if (selected['role']=='buy' and selected['choice']['id'].startswith('weapon_')
                        or selected['role'] not in ('buy','reroll','next_wave','lock')):
                    continue
            for a in row['actions']:
                if a['role']!=('buy' if stage=='shop' else 'upgrade_choice') or not a.get('enabled'):
                    continue
                # BanButton also carries a copy of the buy offer in the native log.
                if stage=='shop' and a.get('name')!='BuyButton':
                    continue
                c=a.get('choice')
                if not c or not c['id'].startswith(('item_','upgrade_')):
                    continue
                priced=value_structure(c)
                if not any(stat_changes(priced).values()):
                    continue
                if priced is not c:
                    c=dict(priced,_plain_prior=menu.rate_trade(build,c,cash))
                if cash is not None and not(c.get('affordable') and 0<=c['price']<=cash):
                    continue
                if cash is not None and build_guides.starter_budget(build,c,cash,rolls):
                    continue
                prior=menu.rate_trade(build,c,cash)
                if prior>0:
                    choices.append((c,prior))
            key=(w,cash,tuple(c['id'] for c,p in choices))
            if choices and key not in seen:
                seen.add(key)
                yield build,cash,choices


def exposure(runs):
    """Learn incoming damage in units of one health bar, from training games only."""
    from collections import defaultdict
    values=defaultdict(list)
    for name in runs:
        match=RUNS/name/'match-001'
        lost=Counter()
        for d in map(json.loads,(match/'damage.jsonl').read_text().splitlines()):
            lost[d['wave']]+=d['lost']
        rows=list(map(json.loads,(match/'waves.jsonl').read_text().splitlines()))
        for row in rows[:-1]:
            w=row['wave']
            # Death censors the rest of the wave. Use this observed loss as
            # a lower bound and retain a heavy tail in the scenario draws.
            values[w].append(lost[w]/max(1.,row['max_hp']))
    return {w:float(np.mean([.6]+[x for j in (w-1,w,w+1) for x in values[j]])) for w in range(2,21)}


def parameters(x,build,pressure_map):
    """Pack one shop alternative for the shared CPU and GPU objective."""
    w=build.wave
    scale=pressure_map[w+1]
    fire,hp,speed,heal,harvest,reach,cost,interest,missing,_,_,luck,recovery,burst=x
    # Price recurring effects against a one-off purchase over at most
    # four waves. Very short builds cannot amortize a cost over that span.
    horizon=min(4,20-w) if len(build.weapons)>=4 else 1
    economy=(harvest+.2*luck-cost)/horizon
    # Front-load offense and compounding income. Only the last six shops
    # price the chance to endure the next wave's damage.
    finish=max(0.,(w-13)/6)
    return (fire,hp,speed,reach,missing,recovery,burst,max(.18,scale),
            economy,.5*interest/horizon,finish,0.)


def targets(x,build,rng,n,pressure_map):
    """Use separate CPU random draws for calibration and held-out validation."""
    return mean_reward(parameters(x,build,pressure_map),draws(rng,n))


def fit(runs,seed=337,n=2048,cap=834,compute=None):
    rng=np.random.default_rng(seed)
    xs,params,seeds=[],[],[]
    pressure_map=exposure(runs)
    for name in runs:
        for build,cash,offers in screens(name,cap):
            state=rng.integers(2**31)
            for c,_ in offers:
                # Sparse early wallets never reach the higher interest tiers.
                # Vary legal balances while retaining the logged price and build.
                wallets=[cash] if cash is None else [cash]+[int(v) for v in rng.integers(
                    max(70,c['price']),max(940,1+c['price']),size=5)]
                for balance in wallets:
                    x=features(build,c,balance,burst=True)
                    xs.append(x)
                    params.append(parameters(x,build,pressure_map))
                    seeds.append(state)
    ys=None
    if compute is not None:
        ys,report=gpu_targets(params,seed)
        compute.update(report)
    if ys is None:
        ys=[mean_reward(p,draws(s,n)) for p,s in zip(params,seeds)]
    x=np.array(xs)
    return np.linalg.solve(x.T@x+.012*np.eye(len(FEATURES)),x.T@ys),len(x)


def upgrade_trials(build,offers,pressure,seed,n):
    """Price the same upgrade now and later with matching pressure draws."""
    later=later_build(build)
    def sample(b):
        xs=np.array([features(b,c,None,burst=True) for c,_ in offers])
        return xs,np.array([targets(x,b,np.random.default_rng(seed),n,pressure) for x in xs])
    x,y=sample(build)
    if later is build:
        return x,np.zeros(len(x)),y
    future,outcomes=sample(later)
    return x,future[:,-2]-x[:,-2],.5*(y+outcomes)


def evaluate(weights,runs,pressure_map,cap=834,prior_weights=None):
    results=[]
    structures=previous_structures=0
    for name in runs:
        for j,(build,cash,offers) in enumerate(screens(name,cap)):
            if cash is not None:
                # Only consider actually payable items, plus the alternative
                # of keeping the cash. Respect the native reserve threshold.
                protected=min(cap,min(834,max(0,build.wave-4)*210)) if len(build.weapons)==6 and build.wave<19 else 0
                offers=[(c,p) for c,p in offers if cash-c['price']>=protected]
            if len(offers)+(cash is not None)<2:
                continue
            if cash is None:
                vals=upgrade_trials(build,offers,pressure_map,34019+j,8192)[2].tolist()
            else:
                vals=[targets(features(build,c,cash,burst=True),build,np.random.default_rng(34019+j),8192,pressure_map) for c,_ in offers]
            keep=[0.] if cash is not None else []
            vals=keep+vals
            old=int(np.argmax(keep+[c['_plain_prior'] if '_plain_prior' in c and not getattr(prior_weights,'structures',False)
                                   else score(prior_weights,build,c,cash,p) for c,p in offers]))
            new=int(np.argmax(keep+[score(weights,build,c,cash,p) for c,p in offers]))
            structure=[False]*len(keep)+[bool(c.get('_structure_credit')) for c,_ in offers]
            structures+=structure[new]
            previous_structures+=structure[old]
            results.append([vals[old],vals[new],old!=new])
    if not results:
        raise ValueError('No independent choices')
    a=np.array(results)
    return dict(decisions=len(results),changed=int(a[:,2].sum()),structures=structures,
                previous_structures=previous_structures,before=a[:,0].mean(),
                after=a[:,1].mean(),delta=(a[:,1]-a[:,0]).mean())


def calibrate(policy,pressure,cap):
    """Fit guide influence on training choices. Preserve the units of the
    native reroll threshold by matching the median best upgrade score.
    """
    guide=np.array([0.,.1,.2,.3,.4,.5,.6,.8,1.,2.])
    grid=np.tile(guide,11)
    later=np.repeat(np.linspace(0.,1.,11),len(guide))
    values=[]
    maxima=[]
    for name in policy['train']:
        for j,(b,cash,offers) in enumerate(screens(name,cap)):
            if cash is not None or len(offers)<2:
                continue
            x,changes,y=upgrade_trials(b,offers,pressure,10891+j,4096)
            signals=(x@policy['weights'])[:,None]+policy['weights'][-2]*np.outer(changes,later)
            scores=np.maximum(0.,np.minimum(45.,100*signals)+np.outer([p for c,p in offers],grid))
            values.append(y[scores.argmax(0)])
            maxima.append(scores.max(0))
    if not values:
        return {}
    means=np.mean(values,axis=0)
    best=int(means.argmax())
    medians=np.median(maxima,axis=0)
    scale=float(np.clip(medians[4]/max(.01,medians[best]),.5,3.))
    return dict(guide=grid[best],scale=scale,later=later[best],decisions=len(values),
                guide_grid=grid.tolist(),later_grid=later.tolist(),means=means.tolist())


def accepted(policy):
    # NumPy scalars would otherwise serialize as nonempty strings in the card.
    return bool(policy['validation']['delta']>=0 and policy.get('paired',{}).get('delta',0)>=0)


def train(out,runs):
    out.mkdir(exist_ok=True,parents=True)
    # Hold complete games out, including all repeated screens and refreshed offers.
    test=runs[::3]
    fit_names=[n for n in runs if n not in test]
    from tools.launch.streamer_budget import fit_budget
    budget=fit_budget(RUNS,runs)
    compute={}
    weights,count=fit(fit_names,cap=budget['cap'],compute=compute)
    policy=dict(schema=3,character=CHAR,structure_armor=2,features=list(FEATURES),weights=weights.tolist(),
                train=fit_names,held_out=test,offers=count,compute=compute,
                simulations=count*compute.get('draws_per_offer',2048))
    policy['objective']='attack_income_finish_v1'
    policy['budget']=budget
    policy['pressure']=exposure(fit_names)
    policy['calibration']=calibrate(policy,policy['pressure'],budget['cap'])
    policy['validation']=evaluate(validate(policy),test,policy['pressure'],cap=budget['cap'])
    if (BASE/'shop-active.json').is_file():
        active=json.loads((BASE/'shop-active.json').read_bytes())
        incumbent=json.loads(Path(active['path']).read_bytes())
        policy['paired']=evaluate(validate(policy),test,policy['pressure'],cap=budget['cap'],prior_weights=validate(incumbent))
    atomic_json(out/'shop.json',policy)
    print(json.dumps({k:v for k,v in policy.items() if k not in ('train','held_out','features')}),flush=True)
    if accepted(policy):
        atomic_json(BASE/'shop-active.json',dict(path=str(out/'shop.json'),sha256=digest(out/'shop.json')))
    return policy


if __name__=='__main__':
    train(BASE/'initial',games())
