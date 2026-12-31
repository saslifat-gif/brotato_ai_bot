"""Dedicated process; does not modify other Python interpreters or DLLs."""
from build import D,ROOT,OUT,DLL,sha
from pathlib import Path
import sys,ctypes as ct,json,time
from collections import Counter
from statistics import mean
from random import Random
import sustainable as rules
sys.path.insert(0,str(D.parent/'cadence51'))
import motion_model as c
import market as m, native, runner as r, batch, gear, prior
import torch,numpy as np
from events import schedule,calendar
P,I,F=ct.c_void_p,ct.c_int,ct.c_double
MODEL=r.CODE/'models/sick'
MAN=r.read(MODEL/'trained/trained.json')
assert MAN['character']=='sick' and MAN['starting_weapon']=='weapon_smg_1' and MAN['danger']==5
API=ct.CDLL(str(DLL))
def ident(t):
    n=5381
    for char in t:n=(33*n+ord(char))&0xffffffff
    return n

def install():
    pins=r.read(OUT/'pins.json')
    assert sha(DLL)==pins['dll'] and all(sha(D/k)==v for k,v in pins['src'].items())
    for name in ('create','start','tick','destroy','observe','result'):
        src=getattr(native.native,name);dst=getattr(API,name)
        dst.argtypes=src.argtypes;dst.restype=src.restype
    for name in ('set_shapes','set_scenario','set_motion'):
        src=getattr(c.api,name);dst=getattr(API,name)
        dst.argtypes=src.argtypes;dst.restype=src.restype
    API.configure.argtypes=[P,I,P,I,P,I];API.counters.argtypes=[P,I,P,I]
    API.steer.argtypes=[P,I,P,P,P];API.steer.restype=None
    API.setup_sick.argtypes=[P,I,I,I,F]
    API.sick_counts.argtypes=[P,I,P];API.sick_counts.restype=None
    API.steer11.argtypes=[P,I,P,P,P,P];API.steer11.restype=None
    assert API.dodge_test()==0
    assert API.sick_tests()==API.tests()==API.attack_tests()==API.motion_tests()==API.cadence_tests()==0
    assert API.volume_tests(*map(c.NAMES.index,['charger','bruiser','baby_alien']))==0
    native.native=m.lib=API
    assert c.base.m is m
    m.campaign.Battle=m.Fight;m.campaign.Market=m.Market
    home=ROOT.parent/'live-team/marathon/fresh/profile/Brotato'
    path,=home.glob('*/save_v3_0.json')
    save=r.read(path)
    assert ident('character_sick') in save['characters_unlocked']
    assert ident('weapon_smg') in save['weapons_unlocked']
    # Build local pools from the isolated profile, never grant locked cards.
    for k,v in m.ITEMS.items():v['unlocked']=ident(k) in save['items_unlocked']
    k='item_baby_with_a_beard'
    assert m.ITEMS[k]['effects'][0]['key']=='projectiles_on_death'
    m.ALL[k]=m.convert(m.ITEMS[k])
    for tier in range(4):
        for phase in ('shop','item_found'):
            m.POOL[phase,tier]=[card for key,card in m.ALL.items() if card['tier']==tier and
                m.ITEMS[key]['unlocked'] and (phase=='shop' or m.ITEMS[key]['loot']) and
                not card['delta']['bounce']]
        m.POOL['upgrade',tier]=[v for v in m.POOL['upgrade',tier] if ident(v['id'].rsplit('_',1)[0]) in save['upgrades_unlocked']]
        assert m.POOL['upgrade',tier]
    assert all(ident(x['id']) in save['items_unlocked'] for t in range(4) for x in m.POOL['shop',t])
    assert not m.ITEMS['item_community_support']['unlocked'] and not m.ITEMS['item_fin']['unlocked']
    r.D=MODEL

def new(seed,arm):
    g=gear.Game('sick',seed)
    b=g.build;b.__class__=m.Build
    b.scaling=[];b.speed_limit=10**6;b.legendary=0;b.offers=Counter();b.next_stats=Counter()
    b.anvil=Random(f'anvil/{seed}');b.totals=Counter()
    b.stats.update(lose_hp_per_second=1,drain=1)
    assert b.hp==22 and b.danger==5 and b.trait==1 and b.cash==30
    assert b.weapons==[(gear.SMG,0)] and b.allowed=={gear.SMG:6}
    g.battle=m.Fight(b,1,seed);g.arm=arm;g.menu_calls=0
    return g

class Lanes(c.base.PolicyWorker):
    def start(self,i,g):
        b=g.battle;s=b.stats
        assert b.build.character=='character_sick' and s['drain']>=1
        assert all(k==gear.SMG for k,t in b.build.weapons)
        b.spawns,horde=schedule(c.META,c.profiles,g.seed,b.wave,s['number_of_enemies'])
        b.bosses=sum(e[1]['is_boss'] for e in b.spawns)
        b.state['wave']['is_horde']=horde
        super().start(i,b)
        ids=np.array([c.NAMES.index(q[1]['id']) for q in b.spawns],dtype=np.uint8)
        assert not API.set_shapes(self.ptr,i,ids.ctypes.data,len(ids),s['pickup_range'])
        assert not API.set_scenario(self.ptr,i,0)
        assert not API.set_motion(self.ptr,i,g.seed,s['enemy_speed'],s['enemy_health'])
        assert not API.setup_sick(self.ptr,i,s['projectiles_on_death'],min(4,s['piercing']),s['piercing_damage'])
    def result(self,i):
        row=super().result(i)
        z=np.empty(4,dtype=np.int32)
        API.sick_counts(self.ptr,i,z.ctypes.data)
        row.update(zip(('beard_shots','secondary_hits','leech_hp','drain_hp'),map(int,z)))
        return row

def style(w):
    if w in (9,11,14,16,18,19):return (1,4,25,5,1.25,.62)
    if w<=7:return (10,1.6,0,.6,1,1)
    if w==20:return (0,2,2,3,1,1)
    return (5.5,2.4,5.2,2.1,1,1)

def tests():
    lane=Lanes(1,0)
    try:
        g=new(91910001,'guide')
        lane.start(0,g)
        for t in range(24):lane.forced([0])
        q=lane.result(0)
        assert q['drain_hp']==1 and q['hp']==21 and q['leech_hp']==0,q
        assert g.battle.stats['hp_regeneration']==-100 and g.battle.stats['lifesteal']==25
        assert all(m.ITEMS['item_'+k]['unlocked'] and ('item_'+k) in m.ALL for k in rules.CORE[:-1])
        assert m.ALL['item_sharp_bullet']['delta']['piercing_damage']==-20
        print('Sick mechanics passed: drain, leech cap, delayed pierce, death shot, profile gates.')
    finally:lane.close()
