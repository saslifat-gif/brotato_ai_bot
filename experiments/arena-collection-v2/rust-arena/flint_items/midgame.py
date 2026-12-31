"""Blue Flint -> sustain and crit. Frozen model, original shop/loot and controls."""
import math,json
from pathlib import Path
from collections import Counter
from statistics import mean
import gather as g
from gather import b,m,t,f,sw,torch,save,digest,D

OUT=D.parent/'runs/flint-mid-86510001'
START=86510001
N=128

def campaign(seed,revised):
    x=g.campaign(seed,True)
    z=x.build
    z.mid_variant=revised
    z.transition=0
    z.pending=None
    z.mid_audit=Counter()
    return x

def finish(x,row):
    z=x.build
    assert not z.pending
    w=x.battle.wave
    tiers=[i+1 for _,i in z.weapons]
    speed=row['kills']*24/max(1,row['ticks'])
    enough=(speed>=3 and row['kills']>=.75*row['spawned'])
    if not z.transition and len(tiers)==6 and min(tiers)>=2 and enough and row['status']!=1:
        z.transition=w
    s=x.battle.stats
    x.log[-1].update(blue_ready=len(tiers)==6 and min(tiers)>=2,kills_per_second=speed,
        opening_stats={k:s[k] for k in ['max_hp','armor','dodge','lifesteal','crit_chance','luck','attack_speed']},
        boxes=int(row['boxes']),crit_heals=int(row['crit_heals']))
    return b.complete(x,row)

def record(x):
    return dict(g.record(x),variant=x.build.mid_variant,transition=x.build.transition,mid_audit=dict(x.build.mid_audit))

def plan(menu,ids,logits,profile):
    z=menu.build
    if not z.mid_variant or not z.transition:return b.rank(menu,ids,logits,profile)
    z.trial_calls+=1
    z.mid_audit['decisions']+=1
    stats=z.effective();w=menu.wave
    shop=menu.phase=='shop'
    push=8<=w<=14
    if z.pending is not None:
        i,card_id=z.pending
        assert shop and i in ids and menu.cards[i]['id']==card_id and menu.cost(menu.cards[i])<=z.cash
        z.pending=None
        z.mid_audit['refills']+=1
        return i
    # Combining is an existing native arena action, NOT a free weapon. Use
    # it only for a legal, affordable blue+ replacement on this same page.
    tiers=[j for _,j in z.weapons]
    assert len(tiers)==6 and min(tiers)>=1
    if shop and w>=8 and min(tiers)<3:
        combos=[]
        for i,card in enumerate(menu.cards):
            if not card or card['weapon']!=m.FLINT or card['tier']<1 or menu.cost(card)>z.cash:continue
            for j,tier in enumerate(tiers):
                if tier not in (1,2) or not menu.mask()[10+j]:continue
                # Prefer making a red from two purples. Otherwise combine
                # blues if needed to equip a better offered weapon.
                if tier==1 and i in ids:continue
                combos.append((tier,card['tier'],-menu.cost(card),j,i))
        if combos:
            _,_,_,j,i=max(combos)
            z.pending=(i,menu.cards[i]['id'])
            z.mid_audit['pair_merges']+=1
            return 10+j
    fragile=stats['lifesteal']<10 or stats['armor']<4 or stats['max_hp']<35
    def score(i):
        if i==5:return 0.
        if i==4:
            if not shop:return 48-3*menu.fee if menu.paid<2 and z.cash>menu.fee+55 else -1e5
            if menu.fee and (menu.paid>=7 or z.cash<menu.fee+42):return -1e5
            return (100 if push and min(tiers)<3 else 52)-1.5*menu.fee
        c=menu.cards[i];key=c['id'];delta=c['delta']
        if c['weapon']:
            assert c['weapon']==m.FLINT
            # Ordinary same-tier purchases auto-merge via the market.
            value=(750 if push else 380)+120*c['tier']
        else:
            if key in ('item_weird_ghost','item_torture','item_handcuffs'):return -1e5
            if key in ('item_gentle_alien','item_mouse') and not z.comfort:return -1e5
            if key=='item_bloody_hand' and stats['lifesteal']<9:return -1e5
            value=m.premium(menu,c)
            def weight(name,target,hi,lo):
                v=stats[name];q=delta[name]
                below=min(target,v+q)-min(target,v)
                return hi*below+lo*(q-below)
            value+=weight('lifesteal',20,124,22)+weight('dodge',60,32,0)
            value+=weight('max_hp',40 if w<10 else 65,43,18)
            value+=weight('armor',6 if w<10 else 12,90,18)
            value+=weight('crit_chance',45,24 if fragile else 41,11)
            value+=weight('speed',14,17,4)+weight('luck',30,4 if w<15 else 1,0)
            value+=delta['melee_damage']*34+delta['percent_damage']*6+delta['attack_speed']*2
            value+=delta['pickup_range']*1.5+delta['hp_regeneration']*7+delta['free_rerolls']*max(20,14*(18-w))
            if key=='item_tentacle':value+=130
            if key in ('item_bag','item_metal_detector','item_baby_gecko') and w<=14:value+=72
            if key=='item_hunting_trophy':value+=max(0,16-w)*stats['crit_chance'] # eligible offers only
        return value-(menu.cost(c)*(.85 if w<=14 else .5) if shop else 0)
    allowed=[i for i in ids if score(i)>-1e4]
    assert allowed
    i=max(allowed,key=lambda i:score(i)+3*float(logits[ids.index(i)]))
    if i<4 and menu.cards[i]['weapon']:z.mid_audit['auto_merges']+=1
    return i

def summary(rows):
    report=sw.stats(rows)
    flips=[x for x in rows if x['transition']]
    events=Counter()
    for r in flips:events.update(r['mid_audit'])
    assert events['pair_merges']==events['refills']
    report.update(transitioned=len(flips),events=events,
        transition_shops=Counter(r['transition'] for r in flips),
        transitioned_wins=sum(r['outcome']!='death' for r in flips),
        mean_boxes=mean(sum(w['boxes'] for w in x['waves']) for x in rows),
        mean_crit_heal=mean(sum(w['crit_heals'] for w in x['waves']) for x in rows))
    return report

def openings(rows,w):
    a=[r['waves'][w-1] for r in rows if r['wave']>=w]
    if not a:return {'n':0}
    return dict(n=len(a),reds=mean(q['tiers'].count(4) for q in a),
        six_red=sum(q['tiers'].count(4)==6 for q in a),
        **{k:mean(q['opening_stats'][k] for q in a) for k in a[0]['opening_stats']})

@torch.no_grad()
def main():
    ck=b.OUT/sw.read(b.OUT/'progress.json')['checkpoint']
    hashes=sw.read(ck/'trained/trained.json')['hashes']
    assert hashes==sw.read(g.OUT/'results.json')['hashes'] and all(digest(ck/'trained'/k)==v for k,v in hashes.items())
    assert set(range(START,START+N)).isdisjoint(sw.read(ck/'trained/trained.json')['train_seeds'])
    OUT.mkdir(exist_ok=False)
    g.setup()
    t.record=record
    f.r.finish_wave=finish
    f.tune.rank=plan
    print('MIDGAME | Loud Ghost Flint D5 | original vs sustain + crit | frozen paired test')
    print('Trigger after 6 blue+ & >=3 kills/s & >=75% killed | red priority shops 8-14')
    engine=g.Collector(128,6,{'loud':ck})
    a=[];c=[]
    try:
        for j in range(0,N,64):
            games=[campaign(seed,flag) for seed in range(START+j,START+j+64) for flag in (False,True)]
            rows,_=t.play(engine,games,False,0,f'MID {j//64+1}/2')
            save(OUT/f'episodes-{j//64+1}.json',rows)
            a.extend(rows[::2]);c.extend(rows[1::2])
            print('D5 wins so far',summary(a)['wins'],'vs',summary(c)['wins'],'of',len(a),flush=True)
    finally:engine.close()
    assert [r['seed'] for r in a]==[r['seed'] for r in c]==list(range(START,START+N))
    for x,y in zip(a,c):
        n=x['transition'] or x['wave']
        assert x['transition']==y['transition'] and x['waves'][:n]==y['waves'][:n]
        if not x['transition']:assert x['outcome']==y['outcome']
    gained=sum(x['outcome']=='death' and y['outcome']!='death' for x,y in zip(a,c))
    lost=sum(y['outcome']=='death' and x['outcome']!='death' for x,y in zip(a,c))
    n=gained+lost
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(gained,lost)+1))/2**n)
    stats={}
    for w in (8,9,11,15,20):
        pairs=[(x,y) for x,y in zip(a,c) if x['transition'] and x['transition']<w and min(x['wave'],y['wave'])>=w]
        stats[w]=[openings([z[i] for z in pairs],w) for i in (0,1)]
    result=dict(before=summary(a),after=summary(c),paired_openings=stats,gained=gained,lost=lost,paired_p=p,
                weights=hashes,policy=digest(Path(__file__)),arena=digest(D/'items.dll'),planner=digest(g.DLL),
                seed_range=[START,START+N-1],fallback=False)
    save(OUT/'results.json',result)
    print('Changed outcomes: gained',gained,'lost',lost,'triggered',result['after']['transitioned'],'/128')
    print('After shop 14, paired survivors:',stats[15])
if __name__=='__main__':main()
