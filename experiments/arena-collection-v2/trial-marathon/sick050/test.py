"""Smoke on recorded SMG frames and buttons; no live session or new campaign."""
import adapter as a
from types import SimpleNamespace as NS
import json,gzip,tempfile
from collections import Counter
from pathlib import Path
a.torch.set_num_interop_threads(1)
a.torch.manual_seed(280)
move=a.Movement()
shop=a.Shop(move)
match=Path('match-049')
frames=list(map(json.loads,gzip.open(match/'samples.jsonl.gz')))
screens=[json.loads(l) for l in (match/'shop.jsonl').read_bytes().splitlines()]
with tempfile.TemporaryDirectory() as temp:
    prev=0
    for w in range(1,18):
        early=move.telemetry.copy()
        for s in frames:
            if s['wave']['number']!=w:continue
            assert s['combat']['character_id']=='character_sick'
            s['combat']['character_id']='character_sick'
            assert move.predict(s,prev)[0] in range(9)
            prev=s['applied']
            move.past.extend(move.past[-1] for _ in range(11))
        if w>=11:assert (move.telemetry==early).all()
        for i,e in enumerate(screens):
            if e['wave']['number']!=w:continue
            if not i or (w,e['phase'])!=(screens[i-1]['wave']['number'],screens[i-1]['phase']):rolls=0
            e['ui']={'actions':e.pop('actions')}
            e['build']['character_id']='character_sick'
            e['build']['stats'].update(stat_lifesteal=25,stat_hp_regeneration=-100)
            menu=NS(stats=Counter(),hp=22,_shop_rerolls=rolls,upgrade_rolls=rolls,output=Path(temp),rejected=set())
            selected=shop.choose(menu,e,None)
            assert selected and selected['enabled'], (i,e['phase'])
            if e.get('selected_role')=='reroll':rolls+=1
    assert shop.steps==len(screens)==132 and move.steps==len(frames)
    result=move.summary()
    print(result,move.telemetry)
    assert result['actual_calls']['shop']==shop.steps and result['latency_ms'][1]<40 and move.telemetry[2]>0
    pins=a.pins()
    assert result['checkpoint']==pins['joint.pt']
    with (a.D/'pins.json').open('x') as f:json.dump(pins,f,indent=2)
    (a.D/'replay.json').write_text(json.dumps(result,indent=2))
