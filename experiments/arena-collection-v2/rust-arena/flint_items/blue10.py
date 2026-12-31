"""Test a six-blue early shopping policy without changing the expanded market."""
import time, gc, math
from collections import Counter
from pathlib import Path
import market as m
from market import sw,t,f,FOLDER as D
import train_items as joblib
from flint_train import save,torch,digest

START,TEST,GOAL=86110001,86210001,10_000_000
OUT=D.parent/'runs/flint-blue10-86110001'
PARENT=D.parent/'runs/flint-items10-85810001/training/batch-07'
# Fixed, rounded common-mob damage goals from the training reference, not
# the current campaign's unseen enemies. No crit or damage proc is assumed.
TARGET=(0,4,7,10,13,15,22,21,24,25,32,34)
def goal(b,w):
    return math.ceil(TARGET[min(w,11)]*max(0,100+b.stats['enemy_health'])/100)
def game(seed,learn,cfg,kind='loud'):
    g=m.game(seed,learn,cfg,kind)
    b=g.build
    b.revised=learn or kind=='trained'
    b.audit=Counter()
    b.comfort=False
    return g

def complete(g,row):
    b=g.build;w=g.battle.wave
    # Only current and completed wave telemetry may inform shop decisions.
    b.comfort=bool(row['status']!=1 and row['hp']>=.75*row['maxhp']
          and row['damage']<=.45*row['maxhp'] and row['kills']>=.80*row['spawned'])
    if w<=10:
        s=g.battle.stats
        threshold=goal(b,w)
        guns=g.battle.state['combat']['weapons']
        g.log[-1].update(armor=s['armor'],melee=s['melee_damage'],target=threshold,
            one_hit_ready=sum(v['damage']>=threshold for v in guns),comfortable=b.comfort,
            gentle=b.items['item_gentle_alien'])
    return m.complete(g,row)

def rank(menu,ids,logits,profile):
    b=menu.build;w=menu.wave
    if not b.revised or w>10:return m.rank(menu,ids,logits,profile)
    b.audit['early_calls']+=1
    s=b.effective()
    count=len(b.weapons)
    blue=sum(tier>=1 for _,tier in b.weapons)
    buying=menu.phase=='shop'
    target=goal(b,w+1)
    hits=[g['damage'] for g in b.guns()]
    short=sum(d<target for d in hits)
    fragile=s['armor']<(2 if w<=4 else 5) or not b.comfort
    safe=b.comfort and s['armor']>=0 and 2*short<=count and count>=4
    use=[];scores=[]
    for j,i in enumerate(ids):
        c=menu.cards[i] if i<4 else None
        if c and c['id']=='item_gentle_alien' and not safe:
            b.audit['gentle_blocked']+=1
            continue
        use.append(i);scores.append(float(logits[j]))
    if not use:raise RuntimeError('No legal menu option')
    def choose(i):
        assert i in ids
        if i<4 and menu.cards[i]['id']=='item_gentle_alien':
            assert safe
            b.audit['gentle_safe']+=1
        return i
    # Keep all six slots filled. Only natural legal offers: the market merges
    # an equal-tier pair automatically on purchase with a full inventory.
    if buying and blue<6:
        flints=[i for i in use if i<4 and menu.cards[i]['weapon']==m.FLINT]
        if count<6 and flints:
            b.trial_calls+=1;b.audit['slot_buys']+=1
            return choose(max(flints,key=lambda i:menu.cards[i]['tier']))
        commons=[i for i in flints if menu.cards[i]['tier']==0]
        if count==6 and commons:
            b.trial_calls+=1;b.audit['white_to_blue']+=1
            return choose(commons[0])
    # Score projected ordinary hits using the exact melee rounding formula.
    for j,i in enumerate(use):
        if i>=4:continue
        c=menu.cards[i];d=c['delta']
        boost=0.
        if c['weapon']:
            if blue<6 and count==6:boost-=210
        else:
            melee=d['melee_damage'];pct=d['percent_damage']
            if melee or pct:
                after=[max(1,math.floor(.5+(g['raw']+melee)*(100+s['percent_damage']+pct)/100)) for g in b.guns()]
                crossed=sum(v>=target for v in after)-count+short
                boost+=90*crossed/max(1,count)+melee*(48 if short else -28)
            boost+=d['armor']*(64 if fragile else 8)
            if c['id']=='item_gentle_alien':boost+=140
        scores[j]+=boost/3
    # Preserve high-value defenses and one-hit breakpoints before paid searches.
    if buying and count==6 and blue<6 and 4 in use:
        can_roll=(menu.fee==0 or (menu.paid<6 and b.cash>=menu.fee+max(24,menu.cost(dict(base=12,offer_wave=w)))))
        if can_roll:
            for i in use:
                if i>=4:continue
                c=menu.cards[i]
                if c['weapon']:continue
                d=c['delta']
                if (short and d['melee_damage']>=2) or (fragile and d['armor']>0) or c['id'] in (
                        'item_gentle_alien','item_cute_monkey','item_bloody_hand','item_mammoth'):
                    break
            else:
                b.trial_calls+=1;b.audit['blue_searches']+=1
                return choose(4)
    return choose(m.rank(menu,use,scores,profile))

def record(g):
    r=m.record(g)
    r.update(rules=dict(g.build.audit),revised=g.build.revised)
    return r

def main():
    OUT.mkdir(exist_ok=False)
    begin=time.monotonic()
    m.install()
    joblib.tests()
    sw.SOURCE=PARENT
    sw.parent=sw.read(PARENT/'trained/trained.json')
    assert all(digest(PARENT/'trained'/k)==h for k,h in sw.parent['hashes'].items())
    assert set(sw.parent['train_seeds']).isdisjoint(range(START,TEST+64))
    sw.OUT,sw.TRAIN,sw.VAL,sw.GOAL=OUT,START,TEST,GOAL
    joblib.OUT,joblib.START,joblib.TEST,joblib.PARENT=OUT,START,TEST,PARENT
    sw.game=joblib.game=game
    f.r.finish_wave=complete
    f.tune.rank=rank
    t.record=record
    torch.manual_seed(START)
    d=OUT/'training';d.mkdir()
    job=dict(trial=1,target=GOAL,offset=0,last=True,config=dict(move_lr=1.e-6,shop_lr=5.e-6))
    save(d/'job.json',job)
    save(OUT/'manifest.json',dict(job=job,goal=GOAL,training_start=START,test_start=TEST,holdout=64,
        parent=sw.parent['hashes'],catalog=m.SUMMARY,fallback=False,w9=sw.W9,
        comparison='Previous expanded checkpoint and rules vs revised strategy plus new weights',
        damage_goals=TARGET,imports={k:digest(D/k) for k in ('catalog.json','items.dll','market.py','blue10.py','train_items.py')}))
    print('LOUD D5 | 10M new steps | Rush six blue Flints | armor + melee breakpoints | conditional Gentle Alien')
    print('Expanded shop, unchanged combat, no forced offers. 64 unseen paired tests after training.')
    sw.train(d,job)
    gc.collect();torch.cuda.empty_cache()
    ck,meta=joblib.audit(d)
    report=joblib.compare(ck,meta)
    data=sw.read(OUT/'paired-episodes.json')
    for x in data[::2]:assert not x['revised']
    for x in data[1::2]:assert x['revised']
    for arm,rows in [('prior',data[::2]),('revised',data[1::2])]:
        openings=[x['waves'][8] for x in rows if x['wave']>=9]
        print(arm,'W9 reached',len(openings),'/64 | six blue or higher',sum(len(q['tiers'])==6 and min(q['tiers'])>=2 for q in openings))
    save(OUT/'progress.json',dict(phase='done',steps=meta['steps'],seconds=time.monotonic()-begin,
                                   checkpoint=str(ck.relative_to(OUT)),evaluation=report))
if __name__=='__main__':main()
