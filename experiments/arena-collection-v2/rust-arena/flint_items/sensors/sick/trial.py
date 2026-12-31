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

def combat(lane,net,games,w):
    n=len(games)
    for i,g in enumerate(games):lane.start(i,g)
    count=lane.live.policy_calls()
    obs=np.zeros((n,native.WIDTH),np.float32)
    past=np.empty((24,n,216),np.float32)
    status=np.zeros(n,np.int32);rec=np.zeros((n,4),np.float32)
    limit=round(games[0].battle.state['wave']['duration']*24)
    draws=np.stack([np.random.default_rng(g.seed*23+w).exponential(size=(limit,9)) for g in games],axis=1).astype('f')
    cfg=np.array([style(w)]*n,'d')
    moves=0
    for t in range(limit):
        API.observe(lane.ptr,n,obs.ctypes.data)
        hist=obs[:,216:1296].reshape(n,5,216)
        for j,age in enumerate(native.AGES):hist[:,j]=past[max(0,t-age)%24] if t else obs[:,:216]
        past[t%24]=obs[:,:216]
        active=status==0
        moves+=int(active.sum())
        costs=np.zeros((n,9),'f')
        costs[active]=batch.cost(net,torch.from_numpy(obs[active])).numpy()
        API.steer(lane.ptr,n,costs.ctypes.data,cfg.ctypes.data,obs.ctypes.data)
        rc=API.tick(lane.ptr,n,costs.ctypes.data,draws[t].ctypes.data,rec.ctypes.data,status.ctypes.data,None)
        if rc:raise RuntimeError(('combat',rc,w,t))
        if status.all():break
    assert status.all() and lane.live.policy_calls()-count==moves
    rows=[lane.result(i) for i in range(n)]
    assert moves==sum(x['ticks'] for x in rows)
    for g,row in zip(games,rows):
        b=g.battle
        tiers=[t+1 for k,t in g.build.weapons]
        g.log.append(dict(wave=w,tiers=tiers,stats={k:b.stats[k] for k in rules.STATS},
            **{k:int(row[k]) for k in ('ticks','status','kills','damage','income','hp','bank','beard_shots','secondary_hits','leech_hp','drain_hp')}))
        m.complete(g,row)
    return moves

def menus(net,games):
    calls=0
    while True:
        todo=[g for g in games if g.phase not in ('done','combat')]
        if not todo:return calls
        x=np.zeros((len(todo),6,100),'f');mask=np.ones((len(todo),6),bool)
        options=[]
        for i,g in enumerate(todo):
            ids,features=m.old_offers(g.menu)
            options.append(ids)
            x[i,:len(ids)]=features;mask[i,:len(ids)]=False
        pred=net(torch.from_numpy(x),torch.from_numpy(mask)).numpy()
        assert np.isfinite(pred).all()
        calls+=len(todo)
        for g,ids,scores in zip(todo,options,pred):
            menu=g.menu
            if menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
                ids=ids+[4];scores[len(ids)-1]=0
            choice=(rules.choose(menu,ids,scores[:len(ids)]) if g.arm=='guide' else prior.rank(menu,ids,scores,'sick'))
            assert choice in ids and menu.mask()[choice]
            if choice<4:
                card=menu.cards[choice]
                if card['kind']=='item':
                    assert m.ITEMS[card['id']]['unlocked']
                    if g.arm=='guide':assert card['id'] not in rules.AVOID
            assert g.step(choice)==0
            g.menu_calls+=1
            assert g.menu_calls<2000

def summary(games):
    logs=[w for g in games for w in g.log]
    wins=sum(g.outcome in ('timer_clear','boss_clear') for g in games)
    return dict(n=len(games),wins=wins,boss=sum(g.outcome=='boss_clear' for g in games),
        timer=sum(g.outcome=='timer_clear' for g in games),mean_wave=mean(len(g.log) for g in games),
        w6=sum(len(g.log)>6 for g in games),w9=sum(len(g.log)>9 for g in games),
        six_by_w6=sum(len(g.log)>=6 and len(g.log[5]['tiers'])==6 for g in games),
        calls=sum(w['ticks'] for w in logs),shop=sum(g.menu_calls for g in games),
        income=sum(w['income'] for w in logs)/len(games),damage=sum(w['damage'] for w in logs)/len(games),
        **{k:sum(w[k] for w in logs) for k in ('beard_shots','secondary_hits','leech_hp','drain_hp')},
        items=sum((g.build.items for g in games),Counter()))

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

@torch.inference_mode()
def main(smoke):
    install();tests()
    torch.manual_seed(91610001)
    movement,shop,parts=r.policies(True)
    for net in parts.values():net.eval().cpu().requires_grad_(False)
    params={k:sum(p.numel() for p in z.parameters()) for k,z in parts.items()}
    assert params['shop']<=1_000_000 and sum(params.values())-params['shop']<=1_536_521
    ids=list(range(91910002,91910006) if smoke else range(91610001,91610033))
    assert not set(ids).intersection(MAN['train_seeds'])
    arms=['stock','guide']
    games=[new(k,arm) for arm in arms for k in ids]
    folder=ROOT/'runs/sick-smg-91610001'
    info=dict(source=rules.URL,dll=sha(DLL),script=sha(Path(__file__)),strategy=sha(D/'sustainable.py'),
        profile='marathon',danger=5,endless=False,character='sick',weapon='smg',ids=ids,
        models=MAN['hashes'],params=params,callback=sha(c.base.POLICY),schedule=sha(D.parent/'cadence51/events.py'),
        catalog=sha(m.FOLDER/'catalog.json'),mpc=False,fallback=False,optimizer_updates=0)
    if not smoke:
        folder.mkdir(exist_ok=False)
        r.save(folder/'manifest.json',info)
    lane=Lanes(len(games),0)
    moves=shops=0;start=time.monotonic()
    try:
        for w in range(1,5 if smoke else 21):
            active=[g for g in games if g.phase!='done']
            if not active:break
            moves+=combat(lane,movement,active,w)
            shops+=menus(shop,active)
            print(f'W{w:02} stock/guide cleared:',[sum(g.arm==a and g.log[-1]["status"]!=1 for g in active) for a in arms],
                f'| active calls {moves:,} | shop {shops:,} | {time.monotonic()-start:.1f}s',flush=True)
    finally:lane.close()
    reports={a:summary([g for g in games if g.arm==a]) for a in arms}
    assert moves==sum(q['calls'] for q in reports.values()) and shops==sum(q['shop'] for q in reports.values())
    if smoke:return
    assert all(g.phase=='done' and g.outcome in ('death','timer_clear','boss_clear') for g in games)
    for a in arms:
        sub=[g for g in games if g.arm==a]
        r.save(folder/(a+'.json'),[dict(seed=g.seed,waves=g.log,events=g.events,outcome=g.outcome,items=g.build.items) for g in sub])
        print(a,reports[a])
    r.save(folder/'summary.json',dict(arms=reports,policy_calls=moves,shop_calls=shops,mpc_calls=0,fallback=False,updates=0))
if __name__=='__main__':main('--smoke' in sys.argv)
