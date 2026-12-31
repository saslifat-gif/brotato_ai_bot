"""Loud movement only; isolated candidate, D5 W17. No native game or save I/O."""
from pathlib import Path
from statistics import mean,median
from collections import Counter
from functools import lru_cache
import sys,time,gzip,json,hashlib
D=Path(__file__).resolve().parent
R=D.parents[1]
BASE=R/'offline-loud-w17-pursuit'
sys.path.insert(0,str(BASE))
from route import Route
from tune import r,torch,Loud
from batch import cost
from common_arena.battle import Battle
from v4 import loud_move
read=r.read
PINS=read(R/'trial-marathon/loud-pins.json')
FILES=['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']
assert r.CODE==BASE and r.digest(BASE/'combat.dll')==read(BASE/'dynamic.json')['backend']
assert loud_move.pins()==PINS==read(R/'trial-marathon/match-044/settings.json')['weights']
for f in FILES:assert r.digest(r.D/'trained'/f)==r.digest(R/'loud-live-11/weights'/f)==PINS[f]
def save(name,data):
    with (D/name).open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
@lru_cache(maxsize=4)
def build_data(n):
    match=R/'trial-marathon'/f'match-{n:03d}'
    q=read(match/'builds.json')['16']
    assert q['character']=='character_loud' and q['difficulty']==5
    shop=json.loads((match/'shop.jsonl').read_bytes().splitlines()[-1])
    items=shop['build']['items']
    assert q['items']==[i['id'] for i in items]
    with gzip.open(match/'samples.jsonl.gz') as f:
        obs=next(s for v in f for s in [json.loads(v)] if s['wave']['number']==17 and abs(s['combat']['move_speed']-(450+4.5*q['stats']['speed']))<1)
    return q,items,obs
def game(seed,source,style,wave=17):
    saved,items,obs=build_data(source)
    g=Loud(seed);g.cfg='burst:radius';g.source=source;g.variant=style
    b=g.build
    b.weapons=[('weapon_smg',int(x[-1])-1) for x in saved['weapons']]
    b.cash,b.level,b.bank=saved['gold'],saved['level'],saved['bag_after_wave']
    b.items=Counter(saved['items']);b.stats=Counter(saved['stats'])
    b.stats['range']-=b.effective()['range']-saved['stats']['range']
    for name in ('number_of_enemies','xp_gain'):
        b.stats[name]=sum(e['value'] for item in items for e in item['effects'] if e['key']==name)
    assert b.stats['number_of_enemies']==35 and b.danger==5
    g.battle=Battle(b,wave,seed)
    c=g.battle.state['combat'];d=obs['combat']
    assert c['move_speed']==round(d['move_speed']) and c['armor']==d['armor']
    assert g.battle.player['health']==obs['player']['health'] and len(c['weapons'])==len(d['weapons'])==6
    for a,z in zip(c['weapons'],d['weapons']):
        assert all(a[k]==z[k] for k in ['id','damage','range','cooldown_frames','projectiles'])
    return g
STYLES={'champion':(5.5,2.4,5.2,2.1,1,1),
        'track':(3,3,14,3,1,.58),'wide':(3,4,16,3,1,.78),
        'lane':(2,4,28,5,1,.64),'sweep':(1,5,42,5,1,.72),
        'intercept':(5.5,2,4,4,1,.42),'center':(4,3,20,4,1,.42),'escape':(0,2,7,8,1,.70)}
class Lab(Route):
    def style(self,g,w):
        if w==17:return STYLES[g.variant]
        return super().style(g,w)
def record(g,row):
    assert row['status'] in (1,2)
    return dict(seed=g.seed,source=g.source,style=g.variant,clear=int(row['status']==2),
        ticks=int(row['ticks']),damage=int(row['damage']),income=int(row['income']),kills=int(row['kills']),
        hp=int(row['hp']),cash=int(row['cash']),seconds=round(row['elapsed'],3))
def summary(rows):
    return dict(n=len(rows),clears=sum(q['clear'] for q in rows),
       **{k:round(mean(q[k] for q in rows),3) for k in ('damage','seconds','income','kills','hp')},
       calls=sum(q['ticks'] for q in rows))
def groups(rec):
    return {s:summary([r for r in rec if r['style']==s]) for s in sorted(set(r['style'] for r in rec))}
@torch.no_grad()
def screen():
    engine=Lab(128,4,True);records=[]
    try:
        for step in range(2):
            games=[game(71241001+16*step+j,44 if j%4 else 38,k) for j in range(16) for k in STYLES]
            rows,_=engine.combat(games,17)
            records.extend(record(g,q) for g,q in zip(games,rows))
    finally:engine.close()
    print(json.dumps(groups(records),indent=1))
    save('screen.json',dict(split='train only',summary=groups(records),rows=records))
if __name__=='__main__':screen()
