"""Legal six-slot SLING upgrade plans. Tiers are zero-based here."""
from dataclasses import dataclass
from collections import Counter
from math import floor
SLING='weapon_slingshot'
@dataclass(frozen=True)
class Plan:
    index:int
    tier:int
    price:int
    merge:int
    final:tuple
    gain:float

def power(t,stats):
    v=stats['attack_speed'];f=(55,52,50,48)[t]
    period=1+max(2,f*100//(100+v) if v>=0 else f*(100-v)//100)
    base=(10,13,16,20)[t]+int(.8*stats['ranged_damage'])
    return max(1,floor(.5+base*(1+stats['percent_damage']/100)))*(2+t)/period

def plan(held,cash,offers,stats):
    """Offers are fresh, unsold SLING buttons (index,tier,price).
    Full inventory: buy directly if matching. Otherwise promote a pair,
    but only with a funded replacement that maintains estimated output."""
    held=tuple(held)
    if not 1<=len(held)<=6 or any(t not in range(4) for t in held):return None
    strength=[power(i,stats) for i in range(4)]
    plans=[]
    for i,t,price in offers:
        if t not in range(4) or not 0<price<=cash:continue
        z=list(held);merge=-1
        if len(z)<6:z.append(t)
        elif t<3 and t in z:z[z.index(t)]=t+1
        else:
            opts=[k for k in range(3) if held.count(k)>=2 and k<=t+1
                  and strength[t]+strength[k+1]>=2*strength[k]-1e-6]
            if not opts:continue
            k=min(opts);merge=z.index(k)
            z.remove(k);z.remove(k);z.extend([k+1,t])
        assert len(z)==min(6,len(held)+1)
        assert sum(2**v for v in z)==sum(2**v for v in held)+2**t
        gain=sum(strength[v] for v in z)-sum(strength[v] for v in held)
        plans.append(Plan(i,t,price,merge,tuple(sorted(z)),gain))
    return max(plans,key=lambda p:(p.tier,p.gain,-p.price),default=None)

def offer_plan(m):
    if m.phase!='shop':return None
    b=m.build
    assert all(k==SLING for k,t in b.weapons)
    offers=[(i,c['tier'],m.cost(c)) for i,c in enumerate(m.cards) if c and c['weapon']==SLING]
    return plan([t for k,t in b.weapons],b.cash,offers,b.effective())

def combine(game,order):
    """Resolve the inventory button first. Revalidate and reserve the exact
    replacement for the following shop-network decision, never a reroll."""
    m=game.menu;b=m.build
    before=tuple(b.weapons);cash=b.cash
    assert m.phase=='shop' and order==offer_plan(m) and len(before)==6 and order.merge>=0
    assert m.mask()[10+order.merge] and m.cost(m.cards[order.index])==order.price<=cash
    button=m.cards[order.index]
    assert game.step(10+order.merge)==0
    assert m is game.menu and m.phase=='shop' and len(b.weapons)==5 and b.cash==cash
    assert m.cards[order.index] is button and m.mask()[order.index] and m.cost(button)==order.price
    assert button['weapon']==SLING and button['tier']==order.tier
    game.events[-1].update(reserved=button['id'],tier_before=before[order.merge][1],price=order.price)


AVOID={'item_weird_ghost','item_torture','item_handcuffs','item_shackles','item_blood_donation','item_bloody_hand',
       'item_sad_tomato','item_estys_couch','item_whetstone'}
def choose(menu,ids,logits,order):
    b=menu.build;s=b.effective();w=menu.wave
    if order:
        assert order.index in ids
        return order.index
    def rank(i,z):
        if i==5:return 0
        if i==4:
            if menu.phase=='upgrade':return 50 if menu.paid<2 and b.cash-menu.fee>=30 else -1e5
            reserve=15+3*w if len(b.weapons)<6 else 27+4*w
            if menu.paid>=7 or menu.fee and b.cash-menu.fee<reserve:return -1e5
            return (113 if len(b.weapons)<6 else 50)-menu.fee
        c=menu.cards[i];d=c['delta'];k=c['id']
        if c['weapon']:return -1e6
        if k in AVOID or d['piercing'] or d['bounce'] or d['lose_hp_per_second']>0:return -1e5
        if s['max_hp']+d['max_hp']<12:return -1e5
        v=dict(max_hp=31 if s['max_hp']<37+4*w else 14,
            lifesteal=46 if s['lifesteal']<40 else 14 if s['lifesteal']<55 else 3,
            ranged_damage=148 if s['ranged_damage']<2*w else 90,
            attack_speed=18,percent_damage=11 if w<10 else 15,
            luck=max(1,8-w*.4),harvesting=max(0,17-w),armor=84 if s['armor']<w else 39,
            dodge=9 if s['dodge']<60 else 0,speed=17 if s['speed']<25 else 6,
            free_rerolls=max(0,17-w)*10,crit_chance=8,range=.7,pickup_range=.8,
            items_price=-max(0,16-w)*2,xp_gain=max(0,12-w))
        score=sum(v.get(k,0)*x for k,x in d.items())
        if k=='item_turret_healing':score+=270 if not b.items[k] else 150
        if k=='item_tardigrade':score+=130
        if menu.phase=='shop':
            score-=menu.cost(c)*(1 if w<7 else .68 if w<14 else .32)
            if len(b.weapons)<6:score-=75
        if menu.phase=='item_found':score-=.35*c['base']
        if score<=0 and menu.phase!='upgrade':return -1e5
        return score+3*max(-5,min(5,float(z)))
    return max(zip(ids,logits),key=lambda pair:rank(*pair))[0]
