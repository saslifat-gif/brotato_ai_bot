"""Legal six-slot SMG upgrade plans. Tiers are zero-based here."""
from dataclasses import dataclass
from collections import Counter
from math import floor
SMG='weapon_smg'
@dataclass(frozen=True)
class Plan:
    index:int
    tier:int
    price:int
    merge:int
    final:tuple
    gain:float

def power(t,stats):
    # Same effective shot and SMG frame arithmetic as gear.Build.guns().
    a=stats['attack_speed'];frames=3 if t==3 else 4
    period=1+max(2,frames*100//(100+a) if a>=0 else frames*(100-a)//100)
    base=(3,4,5,8)[t]+int((.5,.6,.7,.8)[t]*stats['ranged_damage'])
    return max(1,floor(.5+base*(1+stats['percent_damage']/100)))/period

def plan(held,cash,offers,stats):
    """Offers are fresh, unsold SMG buttons (index,tier,price).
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
    assert all(k==SMG for k,t in b.weapons)
    offers=[(i,c['tier'],m.cost(c)) for i,c in enumerate(m.cards) if c and c['weapon']==SMG]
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
    assert button['weapon']==SMG and button['tier']==order.tier
    game.events[-1].update(reserved=button['id'],tier_before=before[order.merge][1],price=order.price)

def decide(m,ids,logits,order,mode,rules):
    if mode=='stock' or m.phase!='shop':
        return rules.choose(m,ids,logits,True)
    if order:
        assert order.index in ids and m.mask()[order.index]
        return order.index
    b=m.build
    # Preserve enough for the next likely SMG. Don't hoard past shop 18.
    if m.wave>=19:return rules.choose(m,ids,logits,True)
    full=len(b.weapons)==6
    target=1 if m.wave<8 else 2 if m.wave<14 else 3
    behind=not full or min(t for _,t in b.weapons)<target
    if not behind:return rules.choose(m,ids,logits,True)
    base=20 if not full or any(t==0 for _,t in b.weapons) else 39
    reserve=max(1,((11+m.wave)*base+10*(m.wave+1))*max(10,100+b.stats['items_price'])//1000)
    keep=[]
    for j,i in enumerate(ids):
        if i<4:
            c=m.cards[i];d=c['delta']
            vital=(d['ranged_damage']>0 or d['piercing']>0 or
                   d['armor']>=2 or d['max_hp']>=5 or c['id']=='item_baby_with_a_beard')
            if not vital and b.cash-m.cost(c)<reserve:continue
        if i==4 and m.fee and b.cash-m.fee<reserve:continue
        keep.append(j)
    assert keep
    return rules.choose(m,[ids[j] for j in keep],[logits[j] for j in keep],True)

def verify(rows):
    for x in rows:
        ev=x['events']
        assert x['shop_calls']+sum(v['role']=='combine' for v in ev)==len(ev)
        for i,v in enumerate(ev):
            if v['role']!='combine':continue
            buy=ev[i+1]
            assert buy['wave']==v['wave'] and buy['role']=='buy' and buy['card']==v['reserved']
            assert buy['cost']==v['price'] and buy['cash']==v['cash']-v['price']>=0
        for a,b in zip(x['waves'],x['waves'][1:]):
            assert len(b['tiers'])>=len(a['tiers']) and len(b['tiers'])<=6

def stats(rows):
    verify(rows)
    result={'manual_merges':sum(e['role']=='combine' for x in rows for e in x['events'])}
    for w,t in ((8,2),(11,2),(14,3),(17,3)):
        a=[x['waves'][w-1] for x in rows if len(x['waves'])>=w]
        result[f'entered_{w}']=len(a)
        result[f'six_tier{t}_w{w}']=sum(len(z['tiers'])==6 and min(z['tiers'])>=t for z in a)
        result[f'mean_red_w{w}']=sum(z['tiers'].count(4) for z in a)/max(1,len(a))
        result[f'mean_rd_w{w}']=sum(z['stats']['ranged_damage'] for z in a)/max(1,len(a))
    return result
