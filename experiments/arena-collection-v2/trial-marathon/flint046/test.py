"""Synthetic adapter tests only. Never connects to Brotato."""
import adapter as a
from types import SimpleNamespace as NS
import json,gzip,time,tempfile,statistics
from pathlib import Path
from collections import Counter
a.torch.manual_seed(276)
assert a.pins()==a.read(a.D/'pins.json')
move=a.Movement()
shop=a.Shop(move)
print('parameters',sum(p.numel() for m in (move.model,move.jepa,move.refiner) for p in m.parameters()),sum(p.numel() for p in shop.net.parameters()))
with gzip.open('match-045/samples.jsonl.gz') as z:
 rows=[json.loads(line) for line in z]
times=[]
for s in rows[::10]:
 t=time.monotonic()
 act=move.predict(s,s['applied'])[0];assert act in range(9)
 times.append(1000*(time.monotonic()-t))
print('replay frames',len(times),'collector counters',move.telemetry,'median ms',statistics.median(times))
with tempfile.TemporaryDirectory() as folder:
 menu=NS(stats=Counter(max_hp=27,percent_damage=30),hp=27,_shop_rerolls=0,upgrade_rolls=0,output=Path(folder),rejected=set())
 for line in Path('match-045/shop.jsonl').read_bytes().splitlines():
    e=json.loads(line)
    e['ui']={'actions':e.pop('actions')}
    for w in e['build']['weapons']:
        w.update(id='weapon_ghost_flint_'+w['id'][-1],base_id='weapon_ghost_flint')
    for x in e['ui']['actions']:
        c=x.get('choice') or {}
        if c.get('id','').startswith('weapon_smg_'):
            c.update(id='weapon_ghost_flint_'+c['id'][-1],base_id='weapon_ghost_flint')
    act=shop.choose(menu,e,None)
    if act:assert act['enabled'] and act['name']!='BanButton'
 print('shop calls',shop.steps)
