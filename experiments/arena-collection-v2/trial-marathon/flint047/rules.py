from types import SimpleNamespace as NS
from collections import Counter
import math
FLINT='weapon_ghost_flint'
def score(m,ids,logits,profile):
    b=m.build
    b.trial_calls+=1
    if b.flint_policy=='search':
        raise ValueError("No fallback")
    assert profile=='loud' and b.flint_policy=='guide'
    s=b.effective()
    w=m.wave
    n=len(b.weapons)
    blue=sum(t>=1 for _,t in b.weapons)
    early=w<=7 or blue<4
    buying=m.phase=='shop'
    # Start with six Flints. Combine into blue, then purple/red in shops 8-14.
    if buying and n<6 and w<=8:
        flints=[i for i in ids if i<4 and m.cards[i]['weapon']==FLINT]
        if flints:return max(flints,key=lambda i:m.cards[i]['tier'])
        if 4 in ids and (m.fee==0 or (m.paid<6 and b.cash>=12+w+m.fee)):return 4
    weights=dict(melee_damage=95 if early else 45,attack_speed=18 if s['attack_speed']<35 else 3,
        percent_damage=6,armor=85 if s['armor']<10 else 34 if s['armor']<15 else 9,
        lifesteal=56 if s['lifesteal']<15 else 30 if s['lifesteal']<40 else 8,
        max_hp=25 if b.hp<55 else 12,dodge=21 if s['dodge']<60 else 0,
        crit_chance=10 if early else 15,speed=19 if s['speed']<22 else 4,
        pickup_range=.9,range=1.1,hp_regeneration=5,luck=1,items_price=-max(0,15-w)*2,
        free_rerolls=max(0,18-w)*12,xp_gain=max(0,12-w))
    def value(i):
        if i==5:return 0
        if i==4:
            if m.phase=='upgrade':return 70-2*m.fee if m.paid<2 and b.cash>m.fee+40 and n==6 else -300
            return 45-m.fee if m.paid<7 and (not m.fee or b.cash>=m.fee+35) else -300
        c=m.cards[i]
        if c['weapon']:
            assert c['weapon']==FLINT
            v=600 if n<6 else (205 if early or 8<=w<=14 else 130)+85*c['tier']
        else:
            v=sum(weights.get(k,0)*q for k,q in c['delta'].items())
            if c['id']=='item_gentle_alien' and w<=7 and s['armor']>=0:v+=80
            if c['id']=='item_mouse' and w>=5:v+=40
        return v-(m.cost(c)*(.92 if w<10 else .56) if buying else 0)
    return max(ids,key=lambda i:value(i)+3*float(logits[ids.index(i)]))

f=NS(score=score)
def premium(m,c):
    if not c or c['kind']!='item':return 0
    k=c['id'][5:]
    b=m.build
    return dict(community_support=380,anvil=440,hunting_trophy=180,giant_belt=180,
        cute_monkey=135,metal_detector=110,bloody_hand=120+10*b.stats['lifesteal'],
        baby_gecko=75,baby_elephant=max(0,2*b.stats['luck']),cyberball=max(0,2*b.stats['luck']),riposte=80,lemonade=28,ugly_tooth=125,tardigrade=90,adrenaline=120,
        vigilante_ring=18*max(0,20-m.wave),grinds_magical_leaf=90*max(0,20-m.wave),
        tentacle=75,bag=40,piggy_bank=80 if m.wave<=12 else 0,handcuffs=-400 if b.hp<52 else -60,
        torture=-300 if b.stats['lifesteal']>=10 else 0,blood_donation=-45,extra_stomach=180,
        lucky_coin=65,power_generator=6*b.stats['speed'],retromations_hoodie=160,
        wisdom=145,triangle_of_power=-35,sad_tomato=-100,shackles=-190,peacock=-120,
        alien_baby=-55).get(k,0)

def rank(m,ids,logits,profile):
    logits=logits.copy()
    for j,i in enumerate(ids):
        if i<4:logits[j]+=premium(m,m.cards[i])/3
    return f.score(m,ids,logits,profile)

m=NS(rank=rank,FLINT=FLINT)
TARGET=(0,4,7,10,13,15,22,21,24,25,32,34)
def goal(b,w):
    return math.ceil(TARGET[min(w,11)]*max(0,100+b.stats['enemy_health'])/100)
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

class RollLedger:
    """Track shop rerolls separately from upgrades and unconfirmed UI clicks."""
    def __init__(self):
        self.wave=None

    def observe(self,state,requests,saved):
        wave=state['wave']['number']
        cash=state['counters']['materials']
        build=state['build']
        items=build.get('items') or ()
        grant=sum(int(e['value']) for item in items for e in item.get('effects',())
                  if e.get('key')=='free_rerolls' and isinstance(e.get('value'),(int,float)))
        inventory=tuple(sorted(i['id'] for i in [*items,*build['weapons']]))
        page=tuple(sorted((a['id'],(a.get('choice') or {}).get('id',''))
                          for a in state['ui']['actions'] if a.get('name')=='BuyButton'))
        saved=saved or {}
        valid=(saved.get('wave',wave)==wave and saved.get('cash',cash)==cash
               and all(type(saved.get(k)) is int and saved[k]>=0 for k in ('free','paid')))
        if self.wave!=wave or requests<self.requests:
            self.pending=False
            self.wave=wave
            self.paid=max(0,requests-grant)
            self.free=max(0,grant-requests)
            source='inventory'
            if valid:
                self.paid,self.free=saved['paid'],saved['free']
                source='snapshot'
        else:
            source='unchanged'
            self.pending=self.pending or requests>self.requests
            if inventory!=self.inventory:
                self.free=max(0,self.free+grant-self.grant)
                self.pending=False
                source='inventory change'
            elif self.pending and (page!=self.page or cash<self.cash):
                self.pending=False
                if cash<self.cash:
                    self.paid+=1
                    self.free=0
                    source='paid roll'
                else:
                    self.free=max(0,self.free-1)
                    source='free roll'
            # A free roll does not change cash. The save can lag one or
            # more pages, so never restore a consumed roll from that save.
            if valid and saved['paid']==self.paid and saved['free']<=self.free:
                self.free=saved['free']
                source='snapshot'
        self.requests,self.cash,self.page=requests,cash,page
        self.inventory,self.grant=inventory,grant
        return self.paid,self.free,source
