"""Check exact joint weights and legal shop buttons in recorded order, no bridge."""
import adapter as a
from types import SimpleNamespace as NS
import json,gzip,tempfile
from collections import Counter
from pathlib import Path
a.torch.manual_seed(277)
move=a.Movement()
shop=a.Shop(move)
match=Path('match-046')
frames=list(map(json.loads,gzip.open(match/'samples.jsonl.gz')))
screens=[json.loads(l) for l in (match/'shop.jsonl').read_bytes().splitlines()]
logs=[json.loads(l) for l in (match/'flint-shop.jsonl').read_bytes().splitlines()]
with tempfile.TemporaryDirectory() as temp:
    prev=0
    for w in range(1,9):
        for s in frames:
            if s['wave']['number']!=w:continue
            assert move.predict(s,prev)[0] in range(9)
            prev=s['applied']
            move.past.extend(move.past[-1] for _ in range(11))
        for i,(e,v) in enumerate(zip(screens,logs)):
            if e['wave']['number']!=w:continue
            if not i or (w,e['phase'])!=(screens[i-1]['wave']['number'],screens[i-1]['phase']):rolls=0
            e['ui']={'actions':e.pop('actions')}
            menu=NS(stats=Counter(v['stats']),hp=v['stats']['max_hp'],_shop_rerolls=rolls,upgrade_rolls=rolls,output=Path(temp),rejected=set())
            assert shop.choose(menu,e,None)['enabled']
            if v['selected']==4:rolls+=1
    assert shop.steps==len(logs)==68 and move.steps==571
    result=move.summary()
    print(result)
    assert result['actual_calls']['shop']==shop.steps and result['latency_ms'][1]<40
    pins=a.pins()
    assert result['checkpoint']==pins['joint.pt']
    with (a.D/'pins.json').open('x') as f:json.dump(pins,f,indent=2)
    (a.D/'replay.json').write_text(json.dumps(result,indent=2))
