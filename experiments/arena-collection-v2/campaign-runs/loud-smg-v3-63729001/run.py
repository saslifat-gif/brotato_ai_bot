"""One offline Loud paired benchmark. No training, live game I/O, or model writes."""
from pathlib import Path
import sys, json, time, statistics, hashlib, csv
from collections import Counter
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PATCH=ROOT/'offline-loud-shop-v3'
START=63729001
N=64
target=OUT/f'paired-{START}.json'
if target.exists():raise FileExistsError(target)
sys.path.insert(0,str(PATCH))
import compare_shop as c
from opening import audit
from route import options
from types import SimpleNamespace
read=c.r.read
digest=c.r.digest
active=read(ROOT/'trial-marathon/match-044/settings.json')
assert (active['character'],active['difficulty'],active['weapon'],active['candidate'])==('character_loud',5,'weapon_smg_1','burst:radius')
pins=active['weights']
orig=read(PATCH/'original/loud-pins.json')
paths={'before':PATCH/'original/live_rank.py','after':PATCH/'candidate/loud-live-11/live_rank.py'}
assert digest(paths['before'])==orig['live_rank.py']!=pins['live_rank.py']==digest(paths['after'])
assert digest(PATCH/'candidate/trial-marathon/v4/loud_move.py')==pins['loud_move.py']
assert set(k for k in pins if orig[k]!=pins[k])=={'loud_move.py','live_rank.py'}
# The deployed live path is already v3. Point the controls at the preserved original.
c.ranks={k:c.read_rank(f) for k,f in paths.items()}
c.here=OUT
weights=['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']
for k in weights:
    assert digest(c.r.D/'trained'/k)==digest(ROOT/'loud-live-11/weights'/k)==pins[k]
for k in ['turn.cpp','route.cpp','tune.py','burst.py','sweep.py','evaluate.py']:
    assert digest(c.base/k)==pins[k]
assert set(range(START,START+N)).isdisjoint({v['seed'] for f in PATCH.glob('paired-*.json') for v in read(f)['records']})
assert digest(c.base/'combat.dll')==digest(c.tune.FAST/'combat.dll')
assert json.loads(json.dumps(audit()))==read(c.base/'audit.json')
assert options['radius']==(.70,6,2.5,1,1,.65)
print("Frozen Loud D5 SMG / burst:radius. Paired seeds",START,START+N-1,flush=True)
wave_rows=[]
finish=c.finish_wave
def record(g,r):
    w=g.battle.wave
    assert g.build.character=='character_loud' and g.build.danger==5 and all(x[0]=='weapon_smg' for x in g.build.weapons)
    rec=dict(policy=g.build_style,seed=g.seed,wave=w,starting_hp=g.battle.player['health'],guns=len(g.build.weapons),starting_cash=g.build.cash,damage=int(r['damage']),hp=int(r['hp']),boss_kills=int(r['bosskills']),ticks=int(r['ticks']),kills=int(r['kills']),income=int(r['income']))
    value=finish(g,r)
    wave_rows.append(dict(rec,outcome=g.waves[-1]['outcome'] if 'outcome' in g.waves[-1] else {1:'death',2:'timer_clear',3:'boss_clear'}[int(r['status'])]))
    return value
c.finish_wave=record
raw_rank=c.compare
def choose(m,ids,logits,k):
    action=raw_rank(m,ids,logits,k)
    assert action in ids
    return action
c.compare=choose
tic=time.monotonic()
c.test(START,N)
rows=read(target)
by={}
for key,s in rows['results'].items():
    games=[r for r in rows['records'] if r['policy']==key]
    by[key]={g['seed']:g['outcome'] in ('boss_clear','timer_clear') for g in games}
    assert len(by[key])==N and all(g['outcome']=='death' or g['wave']==20 for g in games)
    traces=[v for v in wave_rows if v['policy']==key]
    for g in games:
        tr=[v for v in traces if v['seed']==g['seed']]
        assert [z['wave'] for z in tr]==list(range(1,g['wave']+1))
        assert sum(z['damage'] for z in tr)==g['taken']
        assert tr[-1]['outcome']==g['outcome']
    w17=[v for v in traces if v['wave']==17]
    s.update(clears=sum(by[key].values()),deaths_by_wave=dict(Counter(g['wave'] for g in games if g['outcome']=='death')),movement_decisions=sum(v['ticks'] for v in traces),ranking_calls=len(c.timings[key]),wave17_reached=len(w17),wave17_survived=sum(v['outcome']!='death' for v in w17),wave17_mean_damage=statistics.mean(v['damage'] for v in w17))
pairs=Counter(('both_clear' if by['before'][seed] else 'only_v3') if by['after'][seed] else ('only_original' if by['before'][seed] else 'both_fail') for seed in by['before'])
report=dict(arena='common_campaign_v1.1',source='offline simulation, shop ranking comparison; arena supplies legal actions, costs and reroll counters',live_reference='match-044',character='Loud',weapon='SMG',danger=5,policy='burst:radius',start=START,count_per_arm=N,weights={k:pins[k] for k in weights},rank_files={k:digest(v) for k,v in paths.items()},paired=dict(pairs),metrics=rows['results'],seconds=time.monotonic()-tic)
with open(OUT/'waves.csv','x',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=wave_rows[0].keys()); w.writeheader(); w.writerows(wave_rows)
(OUT/'summary.json').write_text(json.dumps(report,indent=2))
print('VERIFIED',report['paired'],report['metrics']['after'],flush=True)
