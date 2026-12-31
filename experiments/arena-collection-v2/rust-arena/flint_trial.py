"""Paired offline test of the featured Loud guide, using the existing melee arena."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys, json, hashlib, time

HERE=Path(__file__).resolve().parent
D=HERE.parent/'offline-roster-builds-v1'
sys.path[:0]=[str(D),str(HERE.parent/'offline-loud-shop-v3')]
import runs as r
import tune, flint_shop
from gear import FLINT
from batch import torch
from ghost import Flint

START=82751001
N=64
OUT=HERE/'runs/flint-guide-82751001'

def score(m,ids,logits,profile):
    b=m.build
    b.trial_calls+=1
    if b.flint_policy=='search':
        return flint_shop.rank(m,ids,logits,profile)
    assert profile=='loud' and b.flint_policy=='guide'
    s=b.effective()
    w=m.wave
    n=len(b.weapons)
    blue=sum(t>=1 for _,t in b.weapons)
    early=w<=7 or blue<4
    buying=m.phase=='shop'
    # Start with six Flints. Combine into blue, then purple/red in shops 8-14.
    if buying and n<6 and w<=8:
        flints=[i for i in ids if i<4 and m.cards[i]['weapon']==FLINT]
        if flints:return max(flints,key=lambda i:m.cards[i]['tier'])
        if 4 in ids and (m.fee==0 or (m.paid<6 and b.cash>=12+w+m.fee)):return 4
    weights=dict(melee_damage=95 if early else 45,attack_speed=18 if s['attack_speed']<35 else 3,
        percent_damage=6,armor=85 if s['armor']<10 else 34 if s['armor']<15 else 9,
        lifesteal=56 if s['lifesteal']<15 else 30 if s['lifesteal']<40 else 8,
        max_hp=25 if b.hp<55 else 12,dodge=21 if s['dodge']<60 else 0,
        crit_chance=10 if early else 15,speed=19 if s['speed']<22 else 4,
        pickup_range=.9,range=1.1,hp_regeneration=5,luck=1,items_price=-max(0,15-w)*2,
        free_rerolls=max(0,18-w)*12,xp_gain=max(0,12-w))
    def value(i):
        if i==5:return 0
        if i==4:
            if m.phase=='upgrade':return 70-2*m.fee if m.paid<2 and b.cash>m.fee+40 and n==6 else -300
            return 45-m.fee if m.paid<7 and (not m.fee or b.cash>=m.fee+35) else -300
        c=m.cards[i]
        if c['weapon']:
            assert c['weapon']==FLINT
            v=600 if n<6 else (205 if early or 8<=w<=14 else 130)+85*c['tier']
        else:
            v=sum(weights.get(k,0)*q for k,q in c['delta'].items())
            if c['id']=='item_gentle_alien' and w<=7 and s['armor']>=0:v+=80
            if c['id']=='item_mouse' and w>=5:v+=40
        return v-(m.cost(c)*(.92 if w<10 else .56) if buying else 0)
    return max(ids,key=lambda i:value(i)+3*float(logits[ids.index(i)]))

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    print('\nGHOST FLINT GUIDE | D5 Loud, 20 waves, 64 paired seeds | separate melee arena')
    print('Baseline: early Flint search. Guide: Flint upgrades, melee, crit, sustain and dodge.')
    print('Modeled core items: Gentle Alien / Mouse. No forced offers. No training.')
    trained=D/'models/loud/trained'
    meta=json.loads((trained/'trained.json').read_bytes())
    assert set(range(START,START+N)).isdisjoint(meta.get('train_seeds',[]))
    hashes={p.name:digest(p) for p in trained.glob('*.pt')}
    assert all(meta['hashes'][k]==v for k,v in hashes.items())
    engine=Flint(N*2,6,{'loud':D/'models/loud'})
    tune.rank=score
    start=time.monotonic()
    games=[]
    for seed in range(START,START+N):
        for mode in ('search','guide'):
            x=r.Game('loud',seed,False)
            assert x.build.weapons==[(FLINT,0)] and x.build.danger==5
            x.mode='search'
            x.arm=x.build.flint_policy=mode
            x.build.trial_calls=0
            x.history=[]
            games.append(x)
    results=[]
    try:
        for w in range(1,21):
            if not games:break
            rows,_=engine.combat(games,w)
            for x,row in zip(games,rows):
                q={k:int(row[k]) for k in ('kills','damage','swings','bonus','ticks','income')}
                s=x.build.effective()
                q.update(wave=w,stats={k:s[k] for k in ('attack_speed','armor','lifesteal','dodge','max_hp','crit_chance','melee_damage')},
                         tiers=[t+1 for _,t in x.build.weapons])
                x.history.append(q)
                r.finish_wave(x,row)
                if x.phase=='done':
                    assert w==20 or x.outcome=='death'
                    results.append(dict(seed=x.seed,mode=x.arm,wave=w,outcome=x.outcome,items=x.build.items,
                                waves=x.history,shop_calls=x.build.trial_calls))
            games=[x for x in games if x.phase!='done']
            live=Counter(x.arm for x in games)
            wins=Counter(q['mode'] for q in results if q['outcome']!='death')
            print(f"W{w:02d} survived | search {live['search']+wins['search']:2d}/64 | guide {live['guide']+wins['guide']:2d}/64 | {time.monotonic()-start:.1f}s")
            r.menus(engine,games)
    finally:
        engine.close()
    summary={}
    for arm in ('search','guide'):
        rows=[q for q in results if q['mode']==arm]
        assert sorted(q['seed'] for q in rows)==list(range(START,START+N))
        summary[arm]=dict(wins=sum(q['outcome']!='death' for q in rows),
            mean_wave=mean(q['wave'] for q in rows),deaths=Counter(q['wave'] for q in rows if q['outcome']=='death'),
            movement_calls=sum(t['ticks'] for q in rows for t in q['waves']),shop_calls=sum(q['shop_calls'] for q in rows),
            six_by_8=sum(any(len(t['tiers'])==6 for t in q['waves'][:8]) for q in rows),
            blue_by_8=sum(any(sum(k>=2 for k in t['tiers'])>=4 for t in q['waves'][:8]) for q in rows))
        print(arm,summary[arm]['wins'],'/ 64 wins | mean wave',round(summary[arm]['mean_wave'],2))
    with (OUT/'results.json').open('x') as f:
        json.dump(dict(source='offline-roster-builds-v1',backend=digest(D/'combat_v2.dll'),weights=hashes,
                       fallback=False,summary=summary,results=results),f,indent=1)
    print('Ghost Flint offline test complete. Live AI unchanged.')
if __name__=='__main__':main()
