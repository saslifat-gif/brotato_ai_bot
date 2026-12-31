"""Compare only wave 17 on paired generated schedules. No game, menu calls or training."""
from collections import Counter
from pathlib import Path
from statistics import mean,median
import json, sys, hashlib, subprocess, gzip

D=Path(__file__).resolve().parent
ROOT=D.parent
STOCK=ROOT/'offline-loud-smg-campaign11'
N=32
START=69352001
MATCHES=(38,44)
STEP=578
def read(p):
    return json.loads(p.read_bytes())
def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def arm_run(arm):
    base={'stock':STOCK,'dynamic':D}[arm]
    sys.path.insert(0,str(base))
    from route import Route
    from tune import Loud,torch,r
    from common_arena.battle import Battle
    from v4 import loud_move
    assert r.CODE.resolve()==base and r.D.resolve()==ROOT/'offline-wr-campaign11-fast/runs/matched64'
    pins=read(ROOT/'trial-marathon/match-044/settings.json')['weights']
    assert loud_move.pins()==pins
    keys=['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']
    for k in keys:assert r.digest(r.D/'trained'/k)==pins[k]
    for k in ['runner.py','tune.py','opening.py','batch.py','phase.py','turn.cpp','route.cpp','sweep.py','burst.py','evaluate.py']:
        assert r.digest(D/k)==r.digest(STOCK/k)
    seeds=set(range(START,START+N*len(MATCHES)))
    assert not seeds.intersection(read(r.D/'trained/trained.json')['train_seeds'])
    for path in STOCK.glob('trials/*/results.json'):
        j=read(path);assert seeds.isdisjoint(range(j['start'],j['start']+j['count']))
    out=dict(arm=arm,weights={k:pins[k] for k in keys},backend=r.digest(base/'combat.dll'),
             controls={},runs={},movement_decisions=0,shop_calls=0)
    def recorded(num):
        m=ROOT/'trial-marathon'/f'match-{num:03d}'
        q=read(m/'builds.json')['16']
        assert q['difficulty']==5 and q['character']=='character_loud' and q['retries']==0
        shop=json.loads((m/'shop.jsonl').read_bytes().splitlines()[-1])
        items=shop['build']['items']
        assert [x['id'] for x in items]==q['items']
        with gzip.open(m/'samples.jsonl.gz') as f:
            start=next(s for line in f for s in [json.loads(line)] if s['wave']['number']==17
                       and abs(s['combat']['move_speed']-(450+4.5*q['stats']['speed']))<1)
        return q,items,start
    def transplant(seed,q,items,obs,w=17):
        g=Loud(seed)
        g.cfg='burst:radius'
        b=g.build
        b.cash,b.level,b.bank=q['gold'],q['level'],q['bag_after_wave']
        b.items=Counter(q['items'])
        b.weapons=[('weapon_smg',int(k[-1])-1) for k in q['weapons']]
        b.stats=Counter(q['stats'])
        b.stats['range']-=b.effective()['range']-q['stats']['range']
        for name in ['number_of_enemies','xp_gain']:
            b.stats[name]=sum(e['value'] for item in items for e in item['effects'] if e['key']==name)
        assert b.stats['number_of_enemies']==35
        g.battle=Battle(b,w,seed)
        sc=g.battle.state
        x=sc['combat'];y=obs['combat']
        assert x['armor']==y['armor'] and sc['player']['health']==obs['player']['health']
        assert x['move_speed']==round(y['move_speed']) and len(x['weapons'])==len(y['weapons'])==6
        for a,c in zip(x['weapons'],y['weapons']):
            assert all(a[k]==c[k] for k in ['id','damage','range','cooldown_frames','projectiles'])
            assert a['crit_chance']==max(0,c['crit_chance'])
        return g
    def events(g):
        return fingerprint([g.seed,g.battle.opening,list(g.battle.spawns)])
    def compact(row):
        return {k:int(row[k]) for k in ['ticks','status','kills','damage','hp','enemies','income']}
    with torch.no_grad():
        inputs=[recorded(n) for n in MATCHES]
        n=N*len(MATCHES)
        engine=Route(n,2,True)
        try:
            # Exercise both normal and route-selected decisions with the new Lane layout.
            for w in [14,16,18,19]:
                games=[transplant(START-10+j,*inputs[j%2],w=w) for j in range(4)]
                rows,_=engine.combat(games,w,limit=240)
                out['controls'][str(w)]=fingerprint(rows)
                out['movement_decisions']+=sum(int(row['ticks']) for row in rows)
            games=[transplant(START+j*N+i,*data) for j,data in enumerate(inputs) for i in range(N)]
            schedules=[events(g) for g in games]
            early={}
            steps=Counter()
            guide=engine.guide
            def checkpoint(games,w,obs,adj):
                steer=guide(games,w,obs,adj)
                def call(lane,a,k):
                    if steps[a]==STEP:
                        early[a]=[compact(lane.result(i)) for i in range(k)]
                    steps[a]+=1
                    steer(lane,a,k)
                return call
            engine.guide=checkpoint
            rows,_=engine.combat(games,17)
            out['movement_decisions']+=sum(int(row['ticks']) for row in rows)
            for lane,a,k in engine.blocks:
                if a not in early: early[a]=[compact(lane.result(i)) for i in range(k)]
            mid=[e for a in sorted(early) for e in early[a]]
            assert len(mid)==n and all(e['ticks']==STEP or e['status']==1 for e in mid)
            extra=[lane.pursuit_result(i) if arm=='dynamic' else {} for lane,a,k in engine.blocks for i in range(k)]
            for j,num in enumerate(MATCHES):
                records=[]
                for i in range(j*N,(j+1)*N):
                    rec=dict(seed=games[i].seed,schedule=schedules[i],at24=mid[i],end=compact(rows[i]),effects=extra[i])
                    assert rec['end']['status'] in (1,2)
                    if arm=='dynamic':
                        eff=extra[i]
                        assert 0<=eff['fast_pursuers']<=eff['boosted_pursuers']<=eff['pursuers']
                        assert 0<=eff['fastest']<=675
                    records.append(rec)
                out['runs'][num]=records
        finally:
            engine.close()
    with (D/(arm+'.json')).open('x') as f:json.dump(out,f,indent=2)

def stats(rows):
    mid=[r['at24'] for r in rows];end=[r['end'] for r in rows]
    return dict(n=len(rows),clears=sum(r['status']==2 for r in end),
        median_damage_at_24s=median(r['damage'] for r in mid),
        median_kills_at_24s=median(r['kills'] for r in mid),
        median_enemies_at_24s=median(r['enemies'] for r in mid),
        mean_damage=round(mean(r['damage'] for r in end),2),
        median_damage=median(r['damage'] for r in end),
        effects_mean={k:round(mean(r['effects'][k] for r in rows),2) for k in rows[0]['effects']},
        any_fast=sum(r['effects'].get('fast_pursuers',0)>0 for r in rows) if rows[0]['effects'] else None)

def paired():
    for name in ['stock','dynamic','paired-wave']:
        if (D/(name+'.json')).exists():raise FileExistsError(name)
    for arm in ['stock','dynamic']:
        subprocess.run([sys.executable,'-B',__file__,arm],cwd=D,check=True)
    a,b=[read(D/(arm+'.json')) for arm in ['stock','dynamic']]
    assert a['backend']!=b['backend'] and a['weights']==b['weights']
    assert a['controls']==b['controls']
    results={}
    for num,rows in a['runs'].items():
        other=b['runs'][num]
        assert len(rows)==len(other)==N
        assert all((p['seed'],p['schedule'])==(q['seed'],q['schedule']) for p,q in zip(rows,other))
        results[num]=dict(stock=stats(rows),dynamic=stats(other))
        print(num,results[num])
    summary=dict(label='Offline wave-only, not native wins',seeds=[START,START+N*len(MATCHES)-1],
        at_seconds=STEP/24,paired=True,controls=list(a['controls']),results=results,
        limitations='Generated encounters and item approximations; no live safety arbiter. Stock elite, XP=0, no Torture or Blood Donation special handling.')
    with (D/'paired-wave.json').open('x') as f:json.dump(summary,f,indent=2)
if __name__=='__main__':
    if len(sys.argv)==1:paired()
    else:arm_run(sys.argv[1])
