"""Exercise the actual pinned Shop.choose with recorded menus. No game inputs."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
import json,hashlib,sys,time,statistics,shutil,importlib.util,tempfile
here=Path(__file__).resolve().parent
root=here.parent
trial=root/'trial-marathon'
live=root/'loud-live-11'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sys.path[:0]=[str(trial),str(trial/'src'),str(root)]
import torch
torch.set_num_threads(1)
from v4 import loud_move as before
assert before.pins()==read(trial/'loud-pins.json')==read(here/'original/loud-pins.json')
stage=here/'candidate'
target=stage/'trial-marathon/v4'
lib=stage/'loud-live-11'
target.mkdir(exist_ok=True,parents=True);lib.mkdir(exist_ok=True,parents=True)
for p in [here/'loud_move.py',trial/'v4/loud_run.py']:shutil.copyfile(p,target/p.name)
for p in [here/'live_rank.py',*[live/f for f in ('live.cpp','live.dll','turn.cpp','route.cpp','tune.py','burst.py','sweep.py','evaluate.py')]]:
    shutil.copyfile(p,lib/p.name)
for p in (live/'weights').glob('*'):
    if p.is_file():
        (lib/'weights').mkdir(exist_ok=True)
        shutil.copyfile(p,lib/'weights'/p.name)
sys.modules.pop('live_rank',None)
spec=importlib.util.spec_from_file_location('loud_candidate',target/'loud_move.py')
after=importlib.util.module_from_spec(spec);spec.loader.exec_module(after)
pins=after.pins()
diff={k for k,v in before.pins().items() if pins[k]!=v}
assert diff=={'loud_move.py','live_rank.py'},diff
(stage/'trial-marathon/loud-pins.json').write_text(json.dumps(pins,indent=2))
assert after.can_buy((1,2,3,4,4),6,4,{})
for inventory in [(3,3,3,4,4,4),(1,2,3,4,4,4),(4,)*6]:
    for tier in range(1,5):
        assert after.can_buy(inventory,6,tier,{})==(tier!=4 and tier in inventory)
assert not after.can_buy((3,)*6,6,0,{'lose_hp_per_second':1})
assert after.can_buy((3,)*6,6,0,{'lose_hp_per_second':0})
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def name(a):
    return (a.get('choice') or {}).get('id') or a['role']
def run():
    shops=[before.Shop(),after.Shop()]
    stats=Counter();timings=[[],[]];late=[];failures=[]
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        d=Path(tmp)
        for number in (37,38):
            src=trial/f'match-{number:03}'
            data=rows(src/'shop.jsonl')
            builds=read(src/'builds.json')
            rejected=set()
            for ix,q in enumerate(data):
                if q['phase']!='shop':continue
                w=q['wave']['number'];b=q['build'];cash=q['counters']['materials']
                if ix==0 or data[ix-1]['phase']!='shop' or data[ix-1]['wave']['number']!=w:
                    rolls=paid=0;rejected.clear()
                raw=Counter({k.removeprefix('stat_'):v for k,v in b['stats'].items()})
                guns=tuple(after.wr.smg_tier(g['id']) for g in b['weapons'])
                slot=b.get('weapon_slots') or 6
                menu=NS(stats=raw,hp=raw['max_hp'],_shop_rerolls=rolls,upgrade_rolls=0,output=d,rejected=rejected)
                state=dict(q,ui={'actions':q['actions']})
                opts=[a for a in q['actions'] if a['id']==q['selected_id']]
                assert opts
                actual=opts[0]
                nextrow=data[ix+1] if ix+1<len(data) else None
                # Neither policy receives a save or a future observation.
                choices=[]
                for j,shop in enumerate(shops):
                    tic=time.perf_counter_ns()
                    act=shop.choose(menu,state,None)
                    timings[j].append((time.perf_counter_ns()-tic)/1e6)
                    assert act and act['enabled']
                    choices.append(name(act))
                    if j==1 and act['role']=='buy':
                        c=act['choice'];tier=after.wr.smg_tier(c['id'])
                        assert c['affordable'] and c['price']<=cash
                        assert not tier or len(guns)<slot or (tier in guns and tier<4)
                        assert not any(e['key']=='lose_hp_per_second' and e.get('value',0)>0 for e in c.get('effects',[]))
                assert shops[1].ledger.paid==paid,(number,w,cash,shops[1].ledger.paid,paid)
                stats['menus']+=1;stats['baseline_matches']+=int(choices[0]==name(actual))
                if q['selected_role']=='buy' and nextrow and nextrow['counters']['materials']==cash and actual['choice']['price']>0:
                    rejected.add((actual['id'],name(actual),cash))
                    failures.append([number,w,name(actual),choices[1]])
                    assert choices[1]!=name(actual)
                if q['selected_role']=='reroll':
                    assert nextrow and nextrow['wave']['number']==w
                    rolls+=1;paid+=int(nextrow['counters']['materials']<cash)
                if w>=13 and q['selected_role']=='next_wave':
                    late.append([number,w,cash,*choices])
                if w==16 and number==38 and q['selected_role']=='next_wave':
                    assert name(actual)=='next_wave' and choices[1]=='item_alien_baby',choices
                    # Also compare both scoring functions against identical recorded
                    # Transformer logits, with the observed paid reroll index.
                    last=rows(d/'smg-shop.jsonl')[-1]['ranking']
                    assert (last['requests'],last['paid'],last['free'],last['fee'])==(4,2,0,30),last
                    assert builds[str(w)]['paid']==last['paid'] and builds[str(w)]['free']==last['free']
                    actual_row=rows(src/'smg-shop.jsonl')[-1]
                    cards={}
                    for a in q['actions']:
                        if a['name']!='BuyButton':continue
                        c=a['choice']
                        if c['id'].startswith('weapon_'):continue
                        delta=after.wr.stat_changes(c)
                        delta.update({k:v for k,v in after.wr.side(c).items() if k in after.wr.SIDE})
                        cards[len(cards)]=dict(weapon=False,delta=delta,price=c['price'])
                    variants=[]
                    for counter in sorted({paid,rolls}):
                        m=NS(wave=w,phase='shop',paid=counter,fee=after.wr.reroll_fee(w,counter,0,0),
                            build=NS(effective=lambda:raw,weapons=guns,cash=cash),cards=cards,cost=lambda c:c['price'])
                        picks=[mod.rank(m,actual_row['legal'],actual_row['logits'],'burst') for mod in (before,after)]
                        assert picks[1]==2
                        simulated=[name(shop.choose(menu,state,{'paid':counter,'free':0})) for shop in (before.Shop(),after.Shop())]
                        logits=rows(d/'smg-shop.jsonl')[-2]['logits']
                        err=max(abs(a-b) for a,b in zip(actual_row['logits'],logits))
                        variants.append(dict(counter=counter,fee=m.fee,error=err,choices=simulated,logged_picks=picks))
                    print('last page',variants)
                    assert variants[-1]['logged_picks']==[5,2]
                    assert all(z['choices'][1]=='item_alien_baby' for z in variants)
                if w==16 and number==38 and q['selected_role']=='next_wave':
                    # The final shop page becomes a controlled test fixture.
                    import copy
                    for money,wave in [(20,16),(1937,16),(224,19)]:
                        sample=copy.deepcopy(state)
                        sample['counters']['materials']=money
                        sample['wave']['number']=wave
                        for a in sample['ui']['actions']:
                            if a['role']=='reroll':a['enabled']=False
                        decision=after.Shop().choose(menu,sample,{'paid':7,'free':0})
                        assert name(decision)==('next_wave' if money<224 else 'item_alien_baby')
        assert len(failures)==14 and stats["menus"]==206,stats
        out=dict(corrected=last,final_page=variants,checks=stats,unsuccessful_buys=failures,late=late,
             median_ms=[statistics.median(t[1:]) for t in timings],
             p95_ms=[sorted(t[1:])[int(.95*(len(t)-1))] for t in timings])
        print(out)
        (here/'checks.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
