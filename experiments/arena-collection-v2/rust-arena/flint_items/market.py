"""Read-only imported tier tables; only enabled and supported base-game items offered."""
import sys,json,ctypes as ct
from collections import Counter,defaultdict
from random import Random
from pathlib import Path
from math import ceil
FOLDER=Path(__file__).resolve().parent
sys.path.insert(0,str(FOLDER.parent))
import flint100_worker as sw
import flint_trial as f
import flint_train as t
import batch,guide,route,native,gear,runner
from gear import economy,campaign,FLINT
import numpy as np

CAT=json.loads((FOLDER/'catalog.json').read_bytes())
ITEMS=CAT['items']
BUFFS='community heal_when_pickup_gold chance_double_gold gold_on_crit_kill giant_crit_damage knockback instant_gold_attracting consumable_heal item_box_gold stomach hit_protection heal_on_crit_kill remove_speed damage_against_bosses torture heal_on_dodge stationary_armor stationary_dodge stationary_attack_speed wisdom triangle potion regen_step crit_major slow_cap stomach_cap drain luck_pct fruit_heal crate_heal legendary_heal elephant cyber riposte'.split()
TRACE='materials doubles monkey_heals fruits boxes legendary bonus_cash protections tooths crit_heals knockbacks trophy_cash belt_hits luck_procs'.split()
FOOD=CAT['food']
SIMPLE=set(economy.STATS)|set(BUFFS)|set('knockback enemy_health enemy_speed piercing piercing_damage explosion_size hp_start_wave hp_cap speed_cap lose_hp_per_second gain_pct_gold_start_wave harvesting_growth hp_regen_bonus fog_visibility bounce'.split())
CUSTOM=set('dmg_when_pickup_gold dmg_when_death dmg_on_dodge stats_end_of_wave stats_on_level_up stats_next_wave upgrade_random_weapon gold_on_crit_kill heal_on_dodge temp_stats_while_not_moving temp_stats_per_interval temp_stats_on_hit consumable_stats_while_max unique_weapon_effects'.split())
SCALES=set('lifesteal speed crit_chance dodge armor living_enemy knockback elemental_damage common_item legendary_item'.split())
def supported(card):
    for e in card['effects']:
        if e['custom']:
            if e['custom'] not in CUSTOM:return False
        elif e['scale']:
            if e['scale'] not in SCALES:return False
        elif e['key'] not in SIMPLE:return False
    return bool(card['effects'])

def convert(c):
    delta=Counter()
    for e in c['effects']:
        if not e['custom'] and not e['scale']:
            delta[e['key']]+=e['value']
    return dict(id=c['id'],kind=c['kind'],tier=c['tier'],base=c['base'],weapon='',delta=delta,
                imported=True,locked=False)
ALL={k:convert(c) for k,c in ITEMS.items() if supported(c)}
POOL=defaultdict(list)
for key,c in ALL.items():
    if not ITEMS[key]['unlocked']:continue
    POOL['shop',c['tier']].append(c)
    if ITEMS[key]['loot']:POOL['item_found',c['tier']].append(c)
for c in CAT['upgrades']:
    assert supported(c)
    POOL['upgrade',c['tier']].append(convert(c))
SUMMARY=dict(base=len(ITEMS),implemented=len(ALL),enabled=sum(len(POOL['shop',j]) for j in range(4)),
             loot=sum(len(POOL['item_found',j]) for j in range(4)),upgrades=len(CAT['upgrades']),
             unsupported=sorted(ITEMS.keys()-ALL.keys()),locked=sorted(k for k,c in ITEMS.items() if not c['unlocked']))

class Build(gear.Build):
    def legal(self,c):
        if c['kind']!='item':return super().legal(c)
        k=c['id']
        if k not in ALL or not ITEMS[k]['unlocked']:return False
        limit=ITEMS[k]['cap']
        return limit<0 or self.items[k]<limit

    def grant(self,c):
        if c['kind']!='item':
            return super().grant(c)
        if not self.legal(c):raise ValueError(c['id'])
        self.apply(c)

    def apply(self,c):
        # Called directly for locked items only by the isolated mechanics tests.
        name=c['id']
        if name=='item_handcuffs':self.hp_cap=self.hp
        if name=='item_shackles':self.speed_limit=self.stats['speed']
        self.stats.update(c['delta'])
        self.items[name]+=1
        for e in ITEMS[name]['effects']:
            k,v,key=e['key'],e['value'],e['custom']
            if e['scale'] or key=='unique_weapon_effects':self.scaling.append(e)
            elif key=='stats_end_of_wave':self.periodic[k]+=v
            elif key=='stats_on_level_up':self.per_level[k]+=v
            elif key=='stats_next_wave':self.next_stats[k]+=v
            elif key=='temp_stats_while_not_moving':self.stats['stationary_'+k]+=v
            elif key=='temp_stats_per_interval':self.stats['wisdom' if k=='percent_damage' else 'regen_step']+=v
            elif key=='temp_stats_on_hit':self.stats['triangle']+=v
            elif key=='dmg_when_pickup_gold':self.stats['elephant']+=1
            elif key=='dmg_when_death':self.stats['cyber']+=1
            elif key=='dmg_on_dodge':self.stats['riposte']+=v
            elif key=='heal_on_dodge':self.stats[key]+=v
            elif key=='gold_on_crit_kill':self.stats[key]+=v
            elif key=='consumable_stats_while_max':
                self.stats['stomach']+=v;self.stats['stomach_cap']+=int(e['second'])
            elif k=='remove_speed':self.stats['slow_cap']=int(e['second'])
            elif k=='giant_crit_damage':self.stats['crit_major']=int(e['second'])
        self.stats['drain']=self.stats['lose_hp_per_second']
        self.stats['potion']=self.stats['hp_regen_bonus']

    def effective(self):
        s=super().effective()
        s['speed']=min(self.speed_limit,s['speed'])
        for e in self.scaling:
            key=e['scale']
            if key=='living_enemy':
                s['community']+=e['value'];continue
            if key in ('common_item','legendary_item'):
                num=sum(v for k,v in self.items.items() if ITEMS[k]['tier']==(3 if key=='legendary_item' else 0))
            elif e['custom']=='unique_weapon_effects':
                num=sum(v==1 for v in Counter(k for k,tier in self.weapons).values())
            else:num=max(0,int(s[key]/e['divisor']))
            s[e['key']]+=num*e['value']
        s['max_hp']=max(1,min(self.hp_cap,s['max_hp']))
        return s

    def harvest(self):
        old=self.stats['harvesting']
        value=super().harvest()
        if old>0:self.stats['harvesting']+=ceil(old*(5+self.stats['harvesting_growth'])/100)-ceil(old*.05)
        if self.items['item_anvil']:
            picks=[j for j,(_,tier) in enumerate(self.weapons) if tier<3]
            if picks:
                i=self.anvil.choice(picks)
                k,tier=self.weapons[i]
                self.weapons[i]=k,tier+1
            else:self.stats['armor']+=2
        return value

class Fight(gear.Fight):
    def __init__(self,b,w,seed):
        if not isinstance(b,Build):return super().__init__(b,w,seed)
        b.cash+=int(b.cash*b.stats['gain_pct_gold_start_wave']/100)
        b.stats['hp_start_next_wave']+=b.stats['hp_start_wave']
        extra=b.next_stats
        b.next_stats=Counter()
        b.stats.update(extra)
        super().__init__(b,w,seed)
        self.temp=extra
        b.stats.subtract(extra)

class Market(gear.Market):
    def fill(self):
        # Retain weapon slots, page sizes and the recorded tier distribution.
        super().fill()
        rng=Random(f'{self.seed}/import/{self.wave}/{self.phase}/{self.pages[self.phase]}')
        used={c['id'] for c in self.cards if c and (c.get('imported') or c['weapon'])}
        b=self.build
        for i,c in enumerate(self.cards):
            if not c or c.get('imported') or c['weapon']:continue
            tier=c['tier']
            if self.phase=='item_found' and b.legendary>0:tier=3
            choices=[q for q in POOL[self.phase,tier] if q['id'] not in used and b.legal(q)]
            if not choices:raise RuntimeError(('No eligible card',self.phase,tier))
            chosen=rng.choice(choices)
            self.cards[i]=dict(chosen,offer_wave=self.wave)
            used.add(chosen['id'])
            b.offers[chosen['id']]+=1
    def act(self,i):
        if self.phase=='item_found' and self.build.legendary and i in (0,5):
            self.build.legendary-=1
        super().act(i)

# Additional value for conditional effects, not a free grant or forced buy.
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

old_offers=runner.offers
def offers(m):
    ids,x=old_offers(m)
    for j,i in enumerate(ids):
        if i>=4 or m.cards[i]['kind']!='item':continue
        c=m.cards[i]
        # Reuse dormant structure / alternative weapon slots in the Flint-only encoding.
        start=len(runner.shop.KEYS)+10+len(runner.shop.DELTA)+4+6
        x[j][start+1]=premium(m,c)/150
        x[j][start+2]=c['delta']['consumable_heal']+c['delta']['heal_when_pickup_gold']/8
    return ids,x

def rank(m,ids,logits,profile):
    logits=logits.copy()
    for j,i in enumerate(ids):
        if i<4:logits[j]+=premium(m,m.cards[i])/3
    return f.score(m,ids,logits,profile)

old_game=sw.game
def game(seed,learn,cfg,kind='loud'):
    g=old_game(seed,learn,None,kind)
    b=g.build
    b.__class__=Build
    b.scaling=[];b.speed_limit=10**6;b.legendary=0;b.offers=Counter();b.next_stats=Counter()
    b.anvil=Random(f'anvil/{seed}');b.totals=Counter()
    g.battle=Fight(b,1,seed)
    return g

def flags(b):
    s=b.stats.copy()
    s.update(luck_pct=max(0,100+s['luck']),fruit_heal=FOOD['consumable_fruit'],
             crate_heal=FOOD['consumable_item_box'],legendary_heal=FOOD['consumable_legendary_item_box'])
    return np.array([s[k] for k in BUFFS],dtype='d')

class Lanes(native.Lanes):
    def start(self,i,b):
        super().start(i,b)
        x=flags(b)
        rates=np.array([CAT['drops'].get(q[1]['id'],(.01,.01)) for q in b.spawns],dtype='d')
        err=lib.configure(self.ptr,i,x.ctypes.data,len(x),rates.ctypes.data,len(rates))
        if err:raise RuntimeError(('configure',err))
    def result(self,i):
        q=super().result(i)
        v=np.zeros(len(TRACE),dtype='d')
        assert lib.counters(self.ptr,i,v.ctypes.data,len(v))==0
        q.update(zip(TRACE,v.tolist()))
        return q

finish=native.finish_wave
def complete(g,row):
    b=g.build
    b.totals.update({k:int(row[k]) for k in TRACE})
    b.legendary=int(row['legendary'])
    assert row['boxes']==row['crates']
    return finish(g,row)

old_record=t.record
def record(g):
    v=old_record(g)
    v.update(items=g.build.items,offered=g.build.offers,pickups=g.build.totals,
         upgrades=[e['card'] for e in g.events if e['role']=='upgrade'],
         recycled=sum(e['role']=='recycle' for e in g.events))
    return v

def install():
    global lib
    lib=ct.CDLL(str(FOLDER/'items.dll'))
    for old,names in [(native.native,('create','destroy','start','observe','tick','result')),
                      (route.route,('choose',)),(guide.lib,('steer',))]:
        for k in names:
            fn=getattr(lib,k);source=getattr(old,k)
            fn.argtypes=source.argtypes;fn.restype=source.restype
    P=ct.c_void_p;I=ct.c_int
    lib.configure.argtypes=[P,I,P,I,P,I];lib.configure.restype=I
    lib.counters.argtypes=[P,I,P,I];lib.counters.restype=I
    native.native=batch.native=route.route=guide.lib=lib
    batch.Lanes=Lanes
    campaign.Battle=Fight;campaign.Market=Market
    f.r.finish_wave=complete;runner.offers=offers
    sw.game=game;f.tune.rank=rank;t.record=record
