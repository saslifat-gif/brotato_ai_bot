"""Search legal policy settings in the frozen v1.1 Loud SMG campaign."""
import sys,time,statistics,math,json
from collections import Counter,defaultdict
from batch import Batch,torch,r,np,finish_wave
from pathlib import Path
from opening import Loud
D=r.CODE
FAST=r.root/'offline-wr-campaign11-fast'
r.D=FAST/'runs/matched64'
# The shop Transformer's logits are blended with a stat-value prior.
# Score only visible offers with the current build, balance, and wave.
def rank(menu,ids,logits,profile):
    w=menu.wave;b=menu.build;s=b.effective();cash=b.cash
    n=len(b.weapons);free=menu.phase!='shop';up=menu.phase=='upgrade'
    if profile=='original':return ids[int(logits.argmax())]
    defense,leech,econ,sp,off,mix,rr=PROFILES[profile]
    life=s['lifesteal'];speed=s['speed']
    armor=s['armor'];hp=s['max_hp'];dodge=s['dodge']
    at=s['attack_speed'];rd=s['ranged_damage']
    eco=max(0,14-w)*econ
    val=dict(harvesting=eco*1.18,xp_gain=eco*.29,items_price=-eco*1.6,free_rerolls=eco*14,
       max_hp=defense*(14 if hp<40 else 9 if hp<65 else 6),
       armor=defense*(43 if armor<12 else 32 if armor<24 else 21),
       lifesteal=leech*(55 if life<6 else 30 if life<12 else 15 if life<20 else 6),
       dodge=defense*(6 if dodge<40 else 3 if dodge<60 else .2),
       hp_regeneration=defense*(9 if life<8 else 5),
       ranged_damage=off*(51 if rd<8 else 32 if rd<15 else 19),
       percent_damage=off*(5.5 if s['percent_damage']<30 else 3.6),
       attack_speed=off*(8 if at<34 else 4 if at<51 else 1),
       crit_chance=off*2,range=off*(.9 if s['range']<75 else .3),
       speed=sp*(16 if speed<17 else 10 if speed<30 else 3 if speed<46 else 1),
       luck=1,pickup_range=1.4,number_of_enemies=-13,hp_start_next_wave=20)
    if profile in ('runner','drain','tempo2','speed'):
        val['speed']=sp*(18 if speed<26 else 12 if speed<42 else 7 if speed<60 else 3)
        val['armor']=defense*(54 if armor<10 else 38 if armor<18 else 22)
        val['lifesteal']=leech*(56 if life<7 else 34 if life<14 else 19 if life<22 else 6)
        val['max_hp']=defense*(19 if hp<38 else 12 if hp<65 else 7)
        val['harvesting']=max(0,14-w)*econ*1.4
        val['number_of_enemies']=-21
        val['attack_speed']=off*(12 if at<1 else 9 if at<34 else 2)
        val['ranged_damage']=off*(64 if rd<6 else 38 if rd<13 else 19)
        val['items_price']=-eco*2.3
        val['xp_gain']=eco*.44
    focused=profile in ('burst','burst2','rush','burst3','burst4','burst5')
    if focused:
        val.update(
            harvesting=eco*1.4,xp_gain=eco*.46,items_price=-eco*2.4,number_of_enemies=-25,
            speed=sp*(19 if speed<20 else 12 if speed<36 else 6 if speed<48 else 2.5),
            max_hp=defense*(18 if hp<39 else 12 if hp<60 else 7),
            armor=defense*(51 if armor<8 else 38 if armor<15 else 23),
            ranged_damage=off*(75 if rd<5 else 57 if rd<11 else 34 if rd<16 else 16),
            lifesteal=leech*(57 if life<6 else 39 if life<11 else 14 if life<16 else 5),
            attack_speed=off*(15 if at<1 else 12.2 if at<34 else 1 if at<40 else .2),
            percent_damage=off*(6 if s['percent_damage']<25 else 4),range=.55)
    scores=[];fee=menu.fee
    for j,i in enumerate(ids):
        if i==5:score=0
        elif i==4:
            if up:
                score=(65 if w<=4 else 88 if w<=9 else 110)-fee*2.2
                if menu.paid>=4 or (n<6 and cash<fee+25):score=-1000
            else:
                reserve=22 if n<6 else (29+w if w<9 else 18+2*w)
                score=(16 if w<5 else 26 if w<10 else 38)-fee
                if cash-fee<reserve or menu.paid>=7:score=-1000
            score*=rr
        else:
            c=menu.cards[i];price=menu.cost(c)
            if c['weapon']:
                score=(400+100*c['tier'] if n<6 else off*(54+33*c['tier']+(22 if c['tier']==2 else 0)))
            else:
                score=sum(val.get(k,0)*v for k,v in c['delta'].items())
                if focused:
                    delta=c['delta']['attack_speed']
                    for cutoff in (1,34):
                        if at<cutoff<=at+delta:score+=75*off
                        if at+delta<cutoff<=at:score-=120*off
                    if c['delta']['ranged_damage']>0 and rd<5 and w<9:score+=38
                    if c['delta']['harvesting']>0 and w<=6:score+=28
                if not free and n<6 and w<=4:score-=40 if c['delta']['harvesting']>0 else 90
            if not free:
                score-=price*(1.12 if w<8 else .85 if w<12 else .66 if w<18 else .24)
            elif not up:score-=c['base']*.38
        scores.append(score+mix*float(logits[j]))
    return ids[int(np.argmax(scores))]
# defense, sustain, investment, speed, offense, learned preferences, reroll value
PROFILES={'balanced':(1,1,1,1,1,2,1),'heal':(1.3,2,1,.9,.8,1,1.2),
          'rapid':(.9,1.2,1.3,1.6,1.35,1,1),'tank':(1.7,1.5,.75,.65,.65,1,1.4),
          'original':None}
def menus(engine,games):
    pending=[g for g in games if g.phase not in ('done','combat')]
    while pending:
        x=np.zeros((len(pending),6,100),'f');mask=np.ones((len(pending),6),bool)
        options=[]
        for i,g in enumerate(pending):
            ids,features=r.offers(g.menu)
            options.append(ids)
            x[i,:len(ids)]=features;mask[i,:len(ids)]=False
        output=engine.shop(torch.from_numpy(x).cuda(),torch.from_numpy(mask).cuda()).cpu().numpy()
        assert np.isfinite(output).all()
        for i,g in enumerate(pending):
            m=g.menu;ids=options[i]
            if g.build_style!='original' and m.phase=='upgrade' and m.mask()[4] and m.paid<4:
                ids=ids+[4];output[i,len(ids)-1]=0
            choice=rank(m,ids,output[i],g.build_style)
            assert g.step(choice)==0
        pending=[g for g in pending if g.phase not in ('combat','done')]
def opening(g):
    b=g.build;s=b.effective()
    return [round(s[k],2) for k in ('max_hp','armor','lifesteal','hp_regeneration','speed','dodge','ranged_damage','attack_speed','harvesting','percent_damage','range')]+[len(b.weapons),b.cash,b.level,round(sum(x['damage']*60/(x['cooldown_frames']+1) for x in b.guns()))]
def summary(records):
    wins=[q for q in records if q['outcome'] in ('boss_clear','timer_clear')]
    return dict(n=len(records),wins=len(wins),both=sum(q['waves'][-1]['bosses_killed']==2 for q in wins),
         deaths=dict(Counter(len(q['waves']) for q in records if q['outcome']=='death')))
@torch.no_grad()
def test(name,configs,count,start,engine_cls=Batch,until=20):
    out=D/'trials'/name
    out.mkdir(exist_ok=False,parents=True)
    assert len(configs)*min(count,128)<=128
    engine=engine_cls(min(128,len(configs)*count),6,True)
    allrec=defaultdict(list);tic=time.monotonic()
    try:
        for first in range(0,count,128):
            games=[]
            for seed in range(start+first,start+min(count,first+128)):
                for cfg in configs:
                    g=Loud(seed,until)
                    assert g.build.danger==5 and g.build.weapons==[('weapon_smg',0)]
                    g.cfg=cfg;g.build_style=cfg.split(':')[0];g.openings=[];g.decisions=0
                    games.append(g)
            for w in range(1,until+1):
                if not games:break
                for g in games:g.openings.append(opening(g))
                rows,_=engine.combat(games,w)
                for g,row in zip(games,rows):
                    g.decisions+=int(row['ticks'])
                    finish_wave(g,row)
                    if g.phase=='done':
                        rec=g.describe();rec.update(steps=g.decisions,builds=g.openings,cfg=g.cfg)
                        allrec[g.cfg].append(rec)
                        r.save(out/(g.cfg.replace(':','-')+'-'+str(g.seed)+'.json'),rec)
                games=[g for g in games if g.phase!='done']
                if w in (1,3,5,8,9,10,11,13,14,16,19,20):
                    print(name,w,dict(Counter(g.cfg for g in games)),round(time.monotonic()-tic,1),flush=True)
                menus(engine,games)
    finally:engine.close()
    result={k:summary(allrec[k]) for k in configs}
    for k in configs:
        assert sorted(q['seed'] for q in allrec[k])==list(range(start,start+count))
        print(k,result[k],flush=True)
        for w in [9,11,14,19]:
            t=[q['builds'][w-1] for q in allrec[k] if len(q['builds'])>=w]
            if t:print(w,np.mean(t,0).round(1).tolist(),flush=True)
    r.save(out/'results.json',dict(start=start,count=count,metrics=result,seconds=time.monotonic()-tic))
    print(result,flush=True)
