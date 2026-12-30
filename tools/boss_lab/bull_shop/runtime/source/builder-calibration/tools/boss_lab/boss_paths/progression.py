# Excerpts of repository progression and stat conversion. See LICENSE.
from collections import Counter
from dataclasses import dataclass, field
from math import ceil,cos,sin,tau
import numpy as np, zlib
from typing import Any
from types import SimpleNamespace
sim=SimpleNamespace(HZ=24,TYPES={})
GUNS=299
RESERVE=GUNS+1+6*4
COINS=RESERVE+2+60*8
EXTRA_SHAPES=COINS+28*3
EFFECTS=EXTRA_SHAPES+22*8
TOWERS=EFFECTS+3
HORDE=TOWERS+1+8*2
ROSTER=HORDE+1
BAG=ROSTER+1
PICKUP=BAG+1
WIDTH=PICKUP+2
PICKUP_EFFECTS=('instant_gold_attracting','pickup_range')
PROXY={**sim.TYPES,'horned_charger':1,'pursuer':2,'tentacle':3,
       'fly':7,'junkie':7,'croc':4,'predator':4,'invoker':3}


def tiers(rows,levels):
    rows[...,193]=sum(levels)/len(levels)
    if rows.shape[-1]>=EFFECTS:
        rows[...,303:324:4]=list(levels)+[0]*(6-len(levels))


ARRIVALS={(1,False):(1.3,1.5),
          (2,False):(1.,2.3,2.),
          (3,False):(1.5,3.6,2.9),
          (4,False):(1.9,3.8,3.1,3.6),
          (5,False):(2.9,3.7,4.9,4.4),
          (6,False):(1.7,4.1,4.2,5.9,7.6),
          (7,False):(3.2,4.7,4.6,5.2,5.1),
          (8,False):(1.2,1.9,3.3,4.3,4.6,4.5),
          (9,False):(6.,8.4,8.9,9.,8.7,8.3),
          (10,False):(3.8,4.4,5.9,8.5,9.3,9.9),
          (11,False):(1.7,2.8,5.1,6.2,6.4,6.3),
          (11,True):(3.5,6.4,8.9,10.8,10.4,10.1),
          (12,False):(4.4,5.3,3.7,7.3,7.0,6.9),
          (12,True):(6.2,9.,8.1,10.6,11.6,11.5),
          (13,False):(3.4,6.5,6.6,7.1,7.3,7.2),
          (14,False):(2.5,4.8,7.7,7.5,8.5,7.7),
          (15,False):(4.3,8.9,9.6,9.2,10.1,10.6),
          (15,True):(6.3,11.,15.3,23.5,36.,36.),
          (16,False):(3.4,5.8,6.3,9.4,8.,10.),
          (17,False):(1.7,2.9,3.4,4.4,7.7,9.9),
          (18,False):(3.2,5.,5.4,8.1,8.9,8.9),
          (19,False):(7.3,10.2,11.,12.1,12.8,13.6),
          (20,False):(1.5,4.5,5.1,3.7,5.2,5.2,5.2,5.2,5.2),
          (14,True):(4.,8.5,12.9,19.8,20.3,21.)}


KINDS=('croc','mantis','rhino','predator','invoker','butcher','colossus','mom','monk','gargoyle')
BASE_SPEED=(350,250,250,300,200,200,300,250,350,350)
RADII={'colossus':48,'mom':56}
def _hash_pair(*values: Any) -> tuple[float, float]:
    token = "|".join(str(value).lower() for value in values if value)
    digest = zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF
    return (
        (float(digest & 0xFFFF) / 32767.5) - 1.0,
        (float((digest >> 16) & 0xFFFF) / 32767.5) - 1.0,
    )


@dataclass
class Build:
    cash:int=30
    bank:int=0
    stats:Counter=field(default_factory=lambda:Counter(max_hp=10))
    weapons:list=field(default_factory=lambda:[1])
    paid:int=0
    skipped:int=0
    recycled:int=0

    def add_weapon(self,tier):
        if not 1<=tier<=4:
            raise ValueError('Invalid weapon tier')
        if len(self.weapons)<6:
            self.weapons.append(tier)
            if isinstance(self,Soldier):
                self.stats['range']+=10
            else:
                self.stats['max_hp']+=3
        elif tier<4 and tier in self.weapons:
            self.weapons.remove(tier)
            self.weapons.append(tier+1)
        else:
            return False
        return True

    def harvest(self):
        gain=self.stats['harvesting']
        self.cash=max(0,self.cash+gain)
        self.stats['harvesting']+=ceil(max(0,gain)*.05)
        return gain


def duration(wave):
    return 90 if wave==20 else min(60,15+wave*5)


def opening(build,wave,*,roll_crit=False):
    """Full campaign uses the native stat basis, without snapshot multipliers."""
    r=np.zeros(WIDTH,np.float32)
    s=build.stats
    hp=max(1,s['max_hp'])
    regen=s['hp_regeneration']
    soldier=isinstance(build,Soldier)
    speed=max(140,450+4.5*(s['speed']-(0 if soldier else build.cash//30)))
    r[:12]=(wave,2048,1536,1024,768,hp,hp,speed,s['armor'],min(60,s['dodge']),
            (regen+1.25)/11.25 if regen>0 else 0,1)
    r[19:23]=(duration(wave),build.cash,1,max(25,(350 if soldier else 300)+s['range']))
    r[192]=s['lifesteal']
    r[GUNS]=len(build.weapons)
    r[EFFECTS:EFFECTS+3]=s['remove_speed'],s['piercing'],s['healing_turrets']
    r[PICKUP:PICKUP+2]=[s[k] for k in PICKUP_EFFECTS]
    for j,t in enumerate(build.weapons):
        if soldier:
            hit=(0,3,6,9,9)[t]+(0,.80,.85,.90,1.)[t]*s['ranged_damage']
            period=(0,1.37,1.28,1.2,1.2)[t]*sim.HZ
        else:
            # Tier bases and frame counts estimated from the logged Slingshots.
            hit=max(1,(0,10,13,16,20)[t]+.8*s['ranged_damage'])
            period=(0,55,52,50,48)[t]*sim.HZ/60
        if not roll_crit:
            hit*=1+np.clip(.03+s['crit_chance']/100,0,1)
        r[300+4*j:304+4*j]=hit,period,.75*period,t
    tiers(r,build.weapons)
    if roll_crit and not soldier:
        r[303:303+4*len(build.weapons):4]+=s['bounce']
    options=(build.bank,s['percent_damage'],s['attack_speed'])
    return r,options


def encounter(row,bosses,rng):
    """Only max HP and first-sighting distance are borrowed from the game."""
    r=row.copy()
    r[13]=r[16]=len(bosses)
    for j,(name,(hp,distance)) in enumerate(bosses.items()):
        kind=KINDS.index(name)
        angle=rng.uniform(0,tau)
        x=np.clip(distance*cos(angle),-975,975)
        y=np.clip(distance*sin(angle),-720,720)
        v=BASE_SPEED[kind]/max(1,np.hypot(x,y))
        wave=int(r[0])
        hit=wave+6 if wave<=12 else 2*wave+1
        r[24+8*j:32+8*j]=x,y,-x*v,-y*v,hp,RADII.get(name,40),hit,PROXY.get(name,0)
        r[195+12*j:207+12*j]=j+1,kind+1,hp,0,0,0,-x,-y,0,-1,*_hash_pair(name)
    return r


@dataclass
class Loadout(Build):
    level: int = 0  # completed level gains, starting at zero
    xp: float = 0.
    items: Counter = field(default_factory=Counter)
    locked: list = field(default_factory=list)
    rerolls: int = 0
    buys: int = 0
    upgrades: int = 0

    def attributes(self):
        s = self.stats
        return (self.level, self.xp, s['xp_gain'], s['crit_chance'], s['luck'],
                s['consumable_heal'], s['trees'], s['damage_turrets'], s['engineering'],
                self.items['item_garden'], s['one_shot_trees'], s['heal_when_pickup_gold'],
                s['heal_on_crit_kill'], s['chance_double_gold'], s['enemy_fruit_drops'],
                s['piercing_damage'])

    def earn(self, result, details):
        self.cash += int(result[7])
        self.bank = int(result[19])
        prior = self.level
        self.level, self.xp = int(details[0]), float(details[1])
        # Passive material generation never counts toward XP. The native
        # simulation has already credited actual pickups during combat.
        harvest = self.harvest()
        self.xp += max(0, harvest)*max(0, 1+self.stats['xp_gain']/100)
        while self.xp >= (self.level+4)**2:
            self.xp -= (self.level+4)**2
            self.level += 1
        self.stats['max_hp'] += self.level-prior
        self.cash += int(details[2])*self.stats['item_box_gold']
        return self.level-prior

    def promote(self, tier):
        if self.add_weapon(tier):
            return True
        # Full and no direct merge. Combine a legal pair to open a slot.
        pair = next((k for k in range(1,4) if self.weapons.count(k) >= 2), None)
        if pair is None:
            return False
        self.weapons.remove(pair)
        self.weapons.remove(pair)
        self.weapons.extend((pair+1, tier))
        return True

@dataclass
class Soldier(Loadout):
    stop_to_fire: bool = True
    stats: Counter = field(default_factory=lambda: Counter(
        max_hp=10, speed=10, pickup_range=200, piercing_damage=-30))

def reroll_fee(wave, paid, free=0, reduction=0):
    if free > 0:
        return 0
    base = 3 * wave // 4 + (paid + 1) * max(1, 2 * wave // 5)
    return ceil(base * (100 - min(90, max(0, reduction))) / 100)
