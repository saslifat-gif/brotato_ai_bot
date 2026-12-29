"""Frozen-actor campaign checks against priced routes from completed games.

Only the offer path, level and crate opportunities, and encounter schedule
are fixed. Combat results, purchases, bag, health and wallet come from the
simulation. This report is independent of checkpoint ranking.
"""
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass,field
import json
from math import ceil,cos,sin,tau
from pathlib import Path
import time

import numpy as np

from tools.launch.streamer_arena import arrival_rate,load_candidate,sim
from tools.launch.streamer_elites import BASE_SPEED,KINDS,RADII
from tools.launch.streamer_shop import BASE,RUNS,games
from tools.launch.streamer_snapshot import EFFECTS,GUNS,HORDE,PICKUP,PICKUP_EFFECTS,PROXY,WIDTH,tiers
from v4.combat_base import _hash_pair
from v4.practice.runtime import atomic_json,digest
from v4.streamer_shop import STRUCTURES


@dataclass(frozen=True)
class Order:
    phase:str
    role:str
    price:int
    name:str
    changes:dict
    tier:int=0


@dataclass(frozen=True)
class Route:
    session:str
    shops:dict
    bosses:dict
    hordes:tuple


def orders(events):
    """Price each transaction locally. Never restore the recorded end build."""
    by_wave=defaultdict(list)
    for a,b in zip(events,events[1:]):
        wave=a['wave']['number']
        if wave!=b['wave']['number']:
            continue
        selected=a['actions'][a['selected_index']]
        role=selected['role']
        if role not in ('buy','upgrade_choice','reroll','take_item','recycle_item'):
            continue
        card=selected.get('choice') or {}
        price=a['counters']['materials']-b['counters']['materials']
        if role=='buy':
            price=card['price']
        if price<0 and role!='recycle_item':
            raise ValueError('Unexpected material refund')
        before=a['build']['stats']
        changes={k.removeprefix('stat_'):v-before[k] for k,v in b['build']['stats'].items()
                 if k in before and v!=before[k]}
        for effect in card.get('effects',()):
            if effect['key'] in ('remove_speed','piercing',*PICKUP_EFFECTS):
                changes[effect['key']]=effect['value']
        name=card.get('id','')
        if name.startswith('weapon_') and not name.startswith('weapon_slingshot_'):
            raise ValueError('Unsupported weapon')
        tier=card['tier']+1 if name.startswith('weapon_slingshot_') else 0
        by_wave[wave].append(Order(a['phase'],role,price,name,changes,tier))
    return dict(by_wave)


def read_route(name,*,only=None):
    match=RUNS/name/'match-001'
    with (match/'shop.jsonl').open() as f:
        events=list(map(json.loads,f))
    exits={a['wave']['number'] for a in events if a['selected_role']=='next_wave'}
    if only is None and not set(range(1,20))<=exits:
        raise ValueError('Campaign requires all 19 shop exits')
    with (match/'encounters.jsonl').open() as f:
        schedule=json.loads(next(f))
    bosses=defaultdict(dict)
    with (match/'combat.jsonl').open() as f:
        for r in map(json.loads,f):
            for e in r.get('elites',()):
                if e['id'] in KINDS:
                    bosses[r['wave']].setdefault(e['id'],(e['max_hp'],e['distance']))
    if ((only in (None,20) and len(bosses.get(20,{}))!=2) or
        any(w not in bosses for w in schedule['elite_waves'] if w<20 and only in (None,w))):
        raise ValueError('Incomplete elite schedule')
    return Route(name,orders(events) if only is None else {},dict(bosses),tuple(schedule['hordes']))


def recorded_starts(name,*,only=None):
    """Independent wave tests only. Never assign these to an ongoing run."""
    match=RUNS/name/'match-001'
    with (match/'shop.jsonl').open() as f:
        exits={r['wave']['number']+1:r['build'] for r in map(json.loads,f)
               if r['selected_role']=='next_wave'}
    with (match/'encounters.jsonl').open() as f:
        bags={r['wave']+1:r['bag_after_wave'] for r in map(json.loads,f)}
    starts={1:Build()}
    with (match/'combat.jsonl').open() as f:
        for r in map(json.loads,f):
            w=r['wave']
            if w in starts or (only is not None and w!=only):
                continue
            if only is not None and duration(w)-r['left']>1.5:
                raise ValueError('No opening observation')
            base=exits[w]
            if any(g.get('base_id')!='weapon_slingshot' for g in base['weapons']):
                raise ValueError('Unsupported wave loadout')
            stats=Counter({k.removeprefix('stat_'):v for k,v in base['stats'].items()})
            stats['armor']=r['stats']['armor']
            stats['max_hp']=int(r['max_hp'])
            for item in base['items']:
                if item['id']=='item_turret_healing':
                    stats['healing_turrets']+=1
                for effect in item.get('effects',()):
                    if effect['key'] in ('remove_speed','piercing',*PICKUP_EFFECTS):
                        stats[effect['key']]+=effect['value']
            levels=[1+g['tier'] for g in base['weapons']]
            starts[w]=Build(r['wallet'],bags[w],stats,levels)
    if only is not None:
        if only not in starts:
            raise ValueError('Missing requested opening')
        return {only:starts[only]}
    if set(starts)!=set(range(1,21)):
        raise ValueError('Missing wave openings')
    return starts


@dataclass
class Build:
    cash:int=30
    bank:int=0
    stats:Counter=field(default_factory=lambda:Counter(max_hp=10))
    weapons:list=field(default_factory=lambda:[1])
    paid:int=0
    skipped:int=0
    recycled:int=0

    def add_weapon(self,tier):
        if not 1<=tier<=4:
            raise ValueError('Invalid Slingshot tier')
        if len(self.weapons)<6:
            self.weapons.append(tier)
            self.stats['max_hp']+=3
        elif tier<4 and tier in self.weapons:
            self.weapons.remove(tier)
            self.weapons.append(tier+1)
        else:
            return False
        return True

    def checkout(self,orders):
        blocked=set()
        for o in orders:
            if o.role=='upgrade_choice':
                # Same level opportunity for every contender, independent
                # of the learned shop's ability to afford a reroll.
                self.stats['max_hp']+=1
            if o.phase in blocked or o.price>self.cash:
                self.skipped+=1
                if o.role=='reroll':
                    blocked.add(o.phase)
                continue
            if o.tier and not self.add_weapon(o.tier):
                self.skipped+=1
                continue
            self.cash-=o.price
            self.paid+=max(0,o.price)
            self.recycled+=max(0,-o.price)
            if o.role in ('reroll','recycle_item') or o.tier:
                continue
            self.stats.update(o.changes)
            if o.name in STRUCTURES:
                self.stats['armor']+=2
            if o.name=='item_turret_healing':
                self.stats['healing_turrets']+=1

    def harvest(self):
        gain=self.stats['harvesting']
        self.cash=max(0,self.cash+gain)
        self.stats['harvesting']+=ceil(max(0,gain)*.05)
        return gain


def duration(wave):
    return 90 if wave==20 else min(60,15+wave*5)


def opening(build,wave,*,roll_crit=False):
    """Full campaign uses the native stat basis, without snapshot multipliers."""
    r=np.zeros(WIDTH,np.float32)
    s=build.stats
    hp=max(1,s['max_hp'])
    regen=s['hp_regeneration']
    speed=max(140,450+4.5*(s['speed']-build.cash//30))
    r[:12]=(wave,2048,1536,1024,768,hp,hp,speed,s['armor'],min(60,s['dodge']),
            (regen+1.25)/11.25 if regen>0 else 0,1)
    r[19:23]=(duration(wave),build.cash,1,max(25,300+s['range']))
    r[192]=s['lifesteal']
    r[GUNS]=len(build.weapons)
    r[EFFECTS:EFFECTS+3]=s['remove_speed'],s['piercing'],s['healing_turrets']
    r[PICKUP:PICKUP+2]=[s[k] for k in PICKUP_EFFECTS]
    for j,t in enumerate(build.weapons):
        # Tier bases and frame counts estimated from the logged Slingshots.
        hit=max(1,(0,10,13,16,20)[t]+.8*s['ranged_damage'])
        if not roll_crit:
            hit*=1+np.clip(.03+s['crit_chance']/100,0,1)
        period=(0,55,52,50,48)[t]*sim.HZ/60
        r[300+4*j:304+4*j]=hit,period,.75*period,t
    tiers(r,build.weapons)
    if roll_crit:
        r[303:303+4*len(build.weapons):4]+=s['bounce']
    options=(build.bank,s['percent_damage'],s['attack_speed'])
    return r,options


def encounter(row,bosses,rng):
    """Only max HP and first-sighting distance are borrowed from the game."""
    r=row.copy()
    r[13]=r[16]=len(bosses)
    for j,(name,(hp,distance)) in enumerate(bosses.items()):
        kind=KINDS.index(name)
        angle=rng.uniform(0,tau)
        x=np.clip(distance*cos(angle),-975,975)
        y=np.clip(distance*sin(angle),-720,720)
        v=BASE_SPEED[kind]/max(1,np.hypot(x,y))
        wave=int(r[0])
        hit=wave+6 if wave<=12 else 2*wave+1
        r[24+8*j:32+8*j]=x,y,-x*v,-y*v,hp,RADII.get(name,40),hit,PROXY.get(name,0)
        r[195+12*j:207+12*j]=j+1,kind+1,hp,0,0,0,-x,-y,0,-1,*_hash_pair(name)
    return r


def battle(lib,model,builds,route,wave,seed,active):
    inputs,options=zip(*(opening(b,wave) for b in builds))
    n=len(builds)
    rows=np.stack(inputs)
    rows[:,HORDE]=wave in route.hordes
    rows[~active,5]=0
    worlds=sim.initialize(lib,rows,seed)
    lib.campaign_start(worlds,n,np.asarray(options,np.float32))
    spawn_rng,actions_rng=map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
    bosses=route.bosses.get(wave,{})
    length=duration(wave)
    rates=np.empty(n,np.float32)
    obs=np.empty((n,sim.OBS),np.float32)
    hashes=np.array([_hash_pair(k) for k in sim.NAMES],np.float32)
    details=np.empty((n,4),np.float32)
    ticks=length*sim.HZ
    for t in range(ticks):
        if t%(10*sim.HZ)==0:
            left=length-t//sim.HZ
            rates.fill(arrival_rate(wave,wave in route.hordes,left,min(10,left)))
            lib.campaign_rate(worlds,n,rates)
        if bosses and t==3*sim.HZ//2:
            entries=np.stack([encounter(r,bosses,spawn_rng) for r in rows])
            lib.campaign_encounter(worlds,n,sim.initialize(lib,entries,seed))
        lib.observe(worlds,n,obs,hashes)
        if t%sim.HZ==0 and not np.any(obs[:,4]>0):
            break
        logits=sim.policy_eval(model,obs)
        actions=(logits+actions_rng.gumbel(size=(n,9))).argmax(1).astype(np.int32)
        lib.step_batch(worlds,n,actions)
    lib.campaign_result(worlds,n,details)
    return sim.results(lib,worlds,ticks),details


def run(lib,model,route,seed,count,tick=lambda *_:None,*,starts=None,checks=0):
    if count<1 or count>512:
        raise ValueError('Expected 1 to 512 campaigns')
    builds=[Build() for _ in range(count)]
    active=np.ones(count,bool)
    cleared=np.zeros(count,int)
    history=[]
    isolated=[]
    if not 0<=checks<=128 or (checks and starts is None):
        raise ValueError('Independent tests require recorded opening builds')
    for wave in range(1,21):
        if not active.any() and not checks:
            break
        cases=builds+([starts[wave]]*checks if checks else [])
        enabled=np.concatenate([active,np.ones(checks,bool)])
        results,details=battle(lib,model,cases,route,wave,seed+wave,enabled)
        if checks:
            v=results[count:]
            isolated.append(dict(wave=wave,trials=checks,cleared=int(v[:,1].sum()),
                kills=float(v[:,6].mean()),loss=float(v[:,3].mean()),income=float(v[:,9].mean()),
                earnings=float(v[:,7].mean()),seconds=float(v[:,8].mean()),
                boss_hp=float(details[count:,2].mean()),boss_finishes=int(details[count:,3].sum())))
        events=[]
        for i in np.flatnonzero(active):
            b=builds[i]
            v=results[i]
            bag,bosses,hp,killed=details[i]
            event=dict(index=int(i),cash=b.cash,max_hp=b.stats['max_hp'],armor=b.stats['armor'],
                       weapons=b.weapons.copy(),bank=b.bank,earned=int(v[7]),income=int(v[9]),
                       kills=int(v[6]),hp=float(v[2]),loss=float(v[3]),healed=float(v[4]),
                       seconds=float(v[8]),alive=bool(v[1]),bosses_left=int(bosses),
                       boss_hp=float(hp),boss_finish=bool(killed))
            active[i]=bool(v[1])
            cleared[i]+=int(active[i])
            b.cash+=int(v[7])
            b.bank=int(bag)
            if active[i] and wave<20:
                paid,skipped,recycled=b.paid,b.skipped,b.recycled
                event['harvest']=b.harvest()
                b.checkout(route.shops.get(wave,()))
                event.update(spent=b.paid-paid,skipped=b.skipped-skipped,refund=b.recycled-recycled)
            event.update(after=b.cash,next_bag=b.bank)
            events.append(event)
        if events:
            history.append(dict(wave=wave,entered=len(events),cleared=int(active.sum()),events=events))
        tick(wave,int(active.sum()),int(cleared.max()))
    return dict(session=route.session,seed=seed,count=count,cleared=cleared.tolist(),
                victories=int((cleared==20).sum()),mean=float(cleared.mean()),best=int(cleared.max()),
                hordes=list(route.hordes),bosses=route.bosses,history=history,isolated=isolated)


def evaluate(out,lib,choice,names,count=8,seed=317024,tick=lambda *_:None,checks=4,*,filename='campaign.json'):
    start=time.monotonic()
    for name in reversed(names):
        info=json.loads((RUNS/name/'verified-game.json').read_bytes())
        if info['wave']==20:
            route=read_route(name)
            break
    else:
        return None
    model=load_candidate(choice)
    starts=recorded_starts(route.session) if checks else None
    report=run(lib,model,route,seed,count,tick,starts=starts,checks=checks)
    report.update(weights=choice['weights'],arena=digest(out/'continuous.so'),
                  elapsed=time.monotonic()-start,mode='recorded_shop_route')
    atomic_json(out/filename,report)
    return report


def paired_campaigns(before,after):
    """Compare whole runs only, pairing by scenario and resampling the pairs."""
    for key in ('seed','count','session','arena','hordes','bosses'):
        if before[key]!=after[key]:
            raise ValueError(f'Campaigns differ in {key}')
    def trials(d):
        return [w['trials'] for w in d['isolated']]
    # The extra actors also consume draws on the shared action RNG.
    if trials(before)!=trials(after):
        raise ValueError('Standalone test counts differ')
    n=before['count']
    a,b=(np.asarray(r['cleared'],dtype=int) for r in (before,after))
    if n<=0 or any(x.shape!=(n,) or np.any((x<0)|(x>20)) for x in (a,b)):
        raise ValueError('Expected one valid wave count per scenario')
    delta=b-a
    rng=np.random.default_rng(15219)
    draws=rng.choice(delta,size=(10000,n)).mean(axis=1)
    return dict(route=before['session'],count=n,seed=before['seed'],arena=before['arena'],
                weights=[r['weights'] for r in (before,after)],
                before=float(a.mean()),after=float(b.mean()),change=float(delta.mean()),
                interval95=np.quantile(draws,[.025,.975]).tolist() if n>1 else None,
                bootstrap_seed=15219,bootstrap_pairs=len(draws),improved=int((delta>0).sum()),
                tied=int((delta==0).sum()),worse=int((delta<0).sum()),
                wave14_clears=[int((x>=14).sum()) for x in (a,b)],
                wins=[int((x==20).sum()) for x in (a,b)])


def failed_wave(out,lib,name,prior,choice,*,count=16,seed=407101):
    """Replay two frozen actors from the same shop exit after a verified loss."""
    info=json.loads((RUNS/name/'verified-game.json').read_bytes())
    if (info.get('result')!='death' or info.get('danger')!=5 or
            info.get('character')!='character_streamer' or not 2<=info['wave']<=20):
        return None
    if not 1<=count<=128:
        raise ValueError('Expected 1 to 128 independent trials')
    wave=info['wave']
    build=recorded_starts(name,only=wave)[wave]
    route=read_route(name,only=wave)
    limit=lib.elite_kinds() if hasattr(lib,'elite_kinds') else 9
    if any(kind not in KINDS[:limit] for kind in route.bosses.get(wave,{})):
        return None
    def check(actor):
        model=load_candidate(actor)
        v,details=battle(lib,model,[build]*count,route,wave,seed,np.ones(count,bool))
        return dict(weights=actor['weights'],cleared=int(v[:,1].sum()),
                    alive=v[:,1].astype(int).tolist(),seconds=float(v[:,8].mean()),
                    loss=float(v[:,3].mean()),kills=float(v[:,6].mean()),
                    boss_finishes=int(details[:,3].sum()))
    old=check(prior)
    new=check(choice) if prior['weights']!=choice['weights'] else old
    diff=np.subtract(new['alive'],old['alive'])
    report=dict(session=name,mode='isolated_failure',wave=wave,horde=wave in route.hordes,
                bosses=route.bosses.get(wave,{}),seed=seed,count=count,arena=digest(out/'continuous.so'),
                cash=build.cash,bank=build.bank,max_hp=build.stats['max_hp'],weapons=build.weapons,
                before=old,after=new,gained=int((diff>0).sum()),lost=int((diff<0).sum()))
    atomic_json(out/'last-wave.json',report)
    return report


def report_window(out,lib,names,state,write,*,prior=None):
    """The actor has already been selected. Never change it on this check."""
    choice=json.loads((BASE/'play.json').read_bytes())
    count,checks=8,4
    completed=0
    def progress(wave,alive,best):
        nonlocal completed
        completed+=alive if wave else 0
        state.update(campaign_count=count,campaign_checks=checks,campaign_wave=wave,
                     campaign_alive=alive,campaign_best=best,campaign_mean=completed/count,
                     waves='1 至 20',progress=.81+.18*wave/20)
        write()
    progress(0,count,0)
    report=evaluate(out,lib,choice,names,count,317024,progress,checks)
    if not report:
        raise ValueError('No complete campaign route')
    final=report['isolated'][-1]
    state['campaign_final']=f"{final['cleared']} / {checks}"
    if prior is not None:
        write()
        try:
            last=failed_wave(out,lib,names[-1],prior,choice)
            if last:
                state.update(last_wave=last['wave'],last_trials=last['count'],
                             last_before=last['before']['cleared'],last_after=last['after']['cleared'])
        except Exception:
            # A partial recording cannot invalidate a completed campaign.
            import traceback
            traceback.print_exc()
    print('Campaign',report['cleared'],'wave 20 standalone',state['campaign_final'],
          'seconds',round(report['elapsed'],1),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=317024)
    p.add_argument('--runs',type=int,default=8)
    p.add_argument('--checks',type=int,default=4)
    p.add_argument('--actor',type=Path,default=BASE/'play.json')
    p.add_argument('--failed-game',help='Use only the opening of a verified failed wave')
    p.add_argument('--prior',type=Path,help='Previous play.json or saved income.json for the paired check')
    args=p.parse_args()
    if args.failed_game and not args.prior:
        p.error('--failed-game requires --prior')
    args.out.mkdir(parents=True,exist_ok=False)
    lib=sim.build(args.out,streamer=True)
    def read_actor(path):
        values=json.loads(path.read_bytes())
        return values.get('chosen',values)
    choice=read_actor(args.actor)
    if args.failed_game:
        result=failed_wave(args.out,lib,args.failed_game,read_actor(args.prior),choice,
                           count=args.runs,seed=args.seed)
        if not result:
            raise ValueError('Expected a verified Streamer loss with an opening build')
        print('Wave',result['wave'],'cleared',result['before']['cleared'],
              '->',result['after']['cleared'],'of',result['count'])
        return
    def log(wave,alive,best):
        print('wave',wave,'alive',alive,'best',best,flush=True)
    names=games()
    report=evaluate(args.out,lib,choice,names,args.runs,args.seed,log,args.checks)
    if report is None:
        raise ValueError('No verified game with a complete store route')
    print(report['cleared'],'in',round(report['elapsed'],2),'seconds')
    if args.prior:
        old=evaluate(args.out,lib,read_actor(args.prior),names,args.runs,args.seed,log,args.checks,
                     filename='prior-campaign.json')
        comparison=paired_campaigns(old,report)
        atomic_json(args.out/'comparison.json',comparison)
        print('Mean change in waves cleared',comparison['change'],'95% interval',comparison['interval95'])


if __name__=='__main__':
    main()
