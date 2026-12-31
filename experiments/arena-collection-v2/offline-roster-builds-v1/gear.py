"""Recommended openings and offer mapping for campaign 1.1."""
from parents import *
from collections import Counter
from functools import lru_cache
from common_arena import campaign,economy
from common_arena.battle import Battle
from math import floor
economy.ACTIONS=22
SMG,SHOT,PISTOL,SLING,STICK,FLINT=['weapon_'+k for k in ['smg','double_barrel_shotgun','pistol','slingshot','stick','ghost_flint']]
KIND={k:i+1 for i,k in enumerate((SMG,SHOT,PISTOL,SLING,STICK,FLINT))}
TRAIT=dict(zip(NAMES,[1,2,3,4,6,7,8,9,10,11]))
TARGET=dict(sick={SMG:6},mutant={SHOT:2,PISTOL:4},apprentice={SMG:6},multitasker={STICK:12},
            loud={FLINT:6},lucky={SLING:6},streamer={SLING:6},soldier={SHOT:6},bull={},well_rounded={SMG:3,SHOT:3})
PRICES={SMG:(20,39,74,149),SHOT:(20,39,74,149),PISTOL:(10,22,45,91),SLING:(15,31,61,122),STICK:(10,22,45,91),FLINT:(12,26,52,105)}
# Base, flat stat coefficient, cooldown, range, critical chance and multiplier.
GUNS={
SMG:([3,4,5,8],[.5,.6,.7,.8],[5/60,5/60,5/60,4/60],[400]*4,[1]*4,1.5),
SHOT:([3,6,9,9],[.8,.85,.9,1],[1.37,1.28,1.2,1.2],[350]*4,[3]*4,2),
PISTOL:([12,20,30,50],[1]*4,[1.2,1.12,1.03,.87],[400]*4,[10,15,20,25],2),
SLING:([10,13,16,20],[.8]*4,[1.22,1.17,1.13,1.1],[300]*4,[3]*4,2),
STICK:([8,9,10,12],[1]*4,[1.29,1.22,1.15,1.09],[175]*4,[3]*4,1.5),
FLINT:([6,9,12,20],[1]*4,[1.23,1.17,1.1,1.04],[170,180,190,200],[3]*4,2)}
class Build(economy.Build):
    @property
    def primitive(self):return 3*max(0,min(6,sum(k in (SLING,STICK) for k,t in self.weapons))-1)
    @property
    def hp(self):return max(1,min(self.hp_cap,self.stats['max_hp']+self.primitive))
    @property
    def burst(self):
        s=self.stats
        return max(1,(30+3*(s['melee_damage']+s['ranged_damage']+s['elemental_damage']))*(1+.01*s['percent_damage'])*(1+.01*s['explosion_damage']))
    @property
    def reach(self):return 200*(1+.01*self.stats['explosion_size'])
    def experience(self,amount):super().experience(amount*self.xpm)
    def effective(self):
        s=self.stats.copy();s['max_hp']=self.hp
        s['range']+=10*max(0,sum(k in (SMG,SHOT,PISTOL) for k,t in self.weapons)-1)
        pairs=max(0,sum(k==FLINT for k,t in self.weapons)-1)
        s['dodge']+=pairs*6;s['armor']-=pairs
        if self.trait==4:s['percent_damage']-=5*len(self.weapons)
        if self.trait==8:s['armor']+=2*s['structures']
        if self.trait==7:s['luck']=100+int((s['luck']-100)*1.25)
        if self.trait==10:s['hp_regeneration']=15+int((s['hp_regeneration']-15)*1.5)
        return s
    def guns(self):
        s=self.effective();guns=[]
        for j,(k,t) in enumerate(self.weapons):
            dmg,coeff,period,reach,crit,mult=GUNS[k];melee=k in (STICK,FLINT)
            base=dmg[t]+int(coeff[t]*s['melee_damage' if melee else 'ranged_damage'])
            if k==STICK:base+=(4,6,8,10)[t]*(len(self.weapons)-1)
            hit=max(1,floor(.5+base*(1+s['percent_damage']/100)))
            rate=s['attack_speed']
            frames=period[t]*60/(1+rate/100) if rate>=0 else period[t]*60*(1-rate/100)
            frames=max(3,round(frames))
            if k==SMG:frames=max(2,((3 if t==3 else 4)*100//(100+rate) if rate>=0 else (3 if t==3 else 4)*(100-rate)//100))+1
            guns.append(dict(id=k,kind=KIND[k],tier=t,attack_type=k,raw=base,damage=hit,
                range=max(40,reach[t]+int(s['range']*(.5 if melee else 1))),
                cooldown_frames=frames-1,cooldown_seconds=frames*j/(60*len(self.weapons)) if k!=SMG else 0.,
                crit_chance=min(1,max(0,(crit[t]+s['crit_chance'])/100)),crit_damage=mult))
        return guns
    def legal(self,c):
        if c['weapon']:
            k,t=c['weapon'],c['tier']
            if k not in self.allowed:return False
            if len(self.weapons)<self.limit and sum(x==k for x,_ in self.weapons)>=self.allowed[k]:return False
            return economy.weapon_allowed(self.weapons,self.limit,k,t)
        if c['id'] in ('item_blood_donation','item_plastic_explosive') and self.trait!=10:return False
        if c['id']=='item_turret' and self.trait!=8:return False
        if c['id']=='item_blood_donation' and self.stats['drain']:return False
        return True
class Fight(Battle):
    def __init__(self,b,w,seed):
        super().__init__(b,w,seed)
        if getattr(b,'trait',0) in (4,6):
            self.state['combat'].update(melee_count=len(b.weapons),ranged_count=0)
campaign.Battle=Fight
catalog0=economy.catalog
@lru_cache(maxsize=1)
def catalog():
    pool={k:list(v) for k,v in catalog0().items()}
    for w in range(1,20):
        for name,t,base,delta in [
           ('blood_donation',2,50,dict(harvesting=40,drain=1)),
           ('plastic_explosive',2,60,dict(explosion_size=25)),
           ('sharp_bullet',0,25,dict(piercing=1,percent_damage=-5)),
           ('bandana',2,75,dict(piercing=1,percent_damage=-10)),
           ('turret',0,13,dict(structures=1)),
           ('baby_gecko',0,18,dict(range=10,pickup_range=25))]:
            if t==2 and w<7:continue
            pool['shop'].append((w,dict(id='item_'+name,kind='item',weapon='',tier=t,base=base,delta=Counter(delta))))
    return pool
economy.catalog=catalog
class Market(economy.Market):
    def fill(self):
        super().fill()
        b=self.build
        if not b.allowed:return
        for c in self.cards:
            if not c or not c['weapon'] or c.get('mapped'):continue
            # Reseed preferred family offers at the recorded SMG frequency.
            if c['weapon']==SMG:
                candidates=list(b.allowed)
                counts=Counter(k for k,t in b.weapons)
                k=max(candidates,key=lambda k:(b.allowed[k]-counts[k])/b.allowed[k])
                if len(b.weapons)==b.limit:
                    matching=[k for k in candidates if (k,c['tier']) in b.weapons]
                    if matching:k=matching[(self.pages[self.phase]+self.wave)%len(matching)]
                c.update(weapon=k,id=k+'_'+str(c['tier']+1),base=PRICES[k][c['tier']],mapped=True)
            elif c['weapon'] in b.allowed:
                # Keep other weapon slots disjoint from the preferred family.
                c.update(weapon='outside',mapped=True)
campaign.Market=Market
class Game(r.Campaign):
    def __init__(self,name,seed,collect=False):
        super().__init__(23,seed,20)
        b=self.build;b.__class__=Build;b.trait=TRAIT[name];b.character='character_'+name
        b.allowed=TARGET[name];b.limit=sum(b.allowed.values())
        b.weapons=[(next(iter(b.allowed)),0)] if b.limit else []
        b.stats=Counter(max_hp=10);b.periodic=Counter();b.per_level=Counter();b.xpm=1
        if name=='apprentice':b.per_level.update(max_hp=-2,melee_damage=2,ranged_damage=1,elemental_damage=1,engineering=1)
        if name=='sick':b.stats.update(max_hp=12,lifesteal=25,hp_regeneration=-100)
        if name=='mutant':b.xpm=1/.34;b.stats.update(items_price=50)
        if name=='multitasker':b.stats.update(percent_damage=20)
        if name=='loud':b.stats.update(percent_damage=30,number_of_enemies=50);b.periodic['harvesting']=-3
        if name=='lucky':b.stats.update(luck=100,attack_speed=-60,xp_gain=-50)
        if name=='soldier':b.stats.update(speed=10,percent_damage=50,attack_speed=50,pickup_range=200)
        if name=='bull':b.stats.update(max_hp=20,armor=10,hp_regeneration=15)
        if name=='well_rounded':b.stats.update(max_hp=5,speed=5,harvesting=8)
        self.battle=Fight(b,1,seed);self.kind=name;self.cfg='burst:radius'
        self.build_style=name;self.trades=[] if collect else None
        self.moves=[];self.log=[]
