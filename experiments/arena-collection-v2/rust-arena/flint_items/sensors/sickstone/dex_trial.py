"""Frozen Lifesteal Slingshot guide test vs SMG. No trainer or live path."""
import sys,ctypes as ct,time,math
from pathlib import Path
from random import Random
from statistics import mean
from math import comb
import dexguide as guide
import compile_dex as lib
HERE=lib.D
sys.path.insert(0,str(HERE.parent/'sickmtl'))
import arena_mtl as a
from arena_mtl import j,r,ROOT,sha,np,torch,record,metrics,transfer
import trial,gear
m=trial.m
SLING=gear.SLING
assert SLING==guide.SLING
P,I=ct.c_void_p,ct.c_int
api=ct.CDLL(str(lib.DLL))
STATE=a.RUN/'batch-01/joint.pt'
SHA='98cf710822f872dc0aa9b346a8b813c011dcc9834a5c5565e1808d1f224ee3d7'
OUT=ROOT/'runs/sick-stone-95810001'
MED='item_turret_healing'
def init():
    meta=r.read(lib.OUT/'pins.json')
    assert all(sha(HERE/k)==v for k,v in meta['src'].items()) and meta['dll']==sha(lib.DLL)
    assert r.read(a.RUN/'manifest.json')['pins']==a.pins() and sha(STATE)==r.read(a.RUN/'training.json')[0]['hash']==SHA
    # Rebind *before* any pool is allocated. Only the new DLL owns lanes.
    a.api=a.parent.rush.api=trial.API=j.API=api
    j.init()
    assert trial.native.native is m.lib is j.batch.native is api
    api.rush.argtypes=[P,I,P,P,P,P,P,P];api.rush.restype=None
    api.earnings.argtypes=[P,I,P];api.earnings.restype=None
    api.stone_counts.argtypes=[P,I,P];api.stone_counts.restype=None
    api.setup_dex.argtypes=[P,I,I,I,P];api.dex_counts.argtypes=[P,I,P];api.dex_counts.restype=None
    assert api.rush_tests()==api.sick_tests()==api.dex_tests()==0
    j.batch.cost=a.inference
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(95810001)
    path,=(ROOT.parent/'live-team/marathon/fresh/profile/Brotato').glob('*/save_v3_0.json')
    save=r.read(path)
    assert trial.ident(SLING) in save['weapons_unlocked'] and trial.ident('character_sick') in save['characters_unlocked']
    assert m.ITEMS[MED]['unlocked'] and not m.ITEMS['item_whetstone']['unlocked']
    assert not any(x['id']=='item_whetstone' for pool in m.POOL.values() for x in pool)
    print('Profile OK: Sick + Slingshot, Medical Turret; Whetstone locked. Native fixtures OK.')
    print('Checkpoint',SHA,'| no optimizer / MPC / fallback',flush=True)

def reload_frames(base,s):
    return max(2,math.floor(base/(1+s/100) if s>=0 else base*(1-s/100)))

class Build(m.Build):
    def guns(self):
        guns=super().guns()
        for i,g in enumerate(guns):
            assert g['id']==SLING and g['kind']==4
            t=g['tier'];s=self.effective()['attack_speed']
            base=(55,52,50,48)[t]
            frames=reload_frames(base,s)
            # The lane applies the seeded partial opening reduction, once.
            g.update(cooldown_frames=frames,cooldown_seconds=frames/60)
        return guns

def opening(seed,arm):
    g=gear.Game('sick',seed)
    b=g.build;b.__class__=Build
    b.scaling=[];b.speed_limit=10**6;b.legendary=0;b.offers=j.Counter();b.next_stats=j.Counter()
    b.anvil=Random(f'anvil/{seed}');b.totals=j.Counter()
    b.stats.update(lose_hp_per_second=1,drain=1)
    assert b.hp==22 and b.danger==5 and b.trait==1 and b.cash==30
    assert b.weapons==[(SLING,0)] and b.allowed=={SLING:6}
    g.battle=m.Fight(b,1,seed);g.arm=arm;g.menu_calls=0
    return g

start_lane=j.Worker.start
def launch(lane,i,battle):
    g=battle.owner
    b=battle.build
    if SLING not in b.allowed:return start_lane(lane,i,battle)
    assert battle is g.battle and b.character=='character_sick' and battle.stats['drain']>=1
    c=trial.c;s=battle.stats
    battle.spawns,horde=trial.schedule(c.META,c.profiles,g.seed,battle.wave,s['number_of_enemies'])
    battle.bosses=sum(e[1]['is_boss'] for e in battle.spawns)
    battle.state['wave']['is_horde']=horde
    c.base.PolicyWorker.start(lane,i,battle)
    ids=np.array([c.NAMES.index(q[1]['id']) for q in battle.spawns],dtype=np.uint8)
    assert not api.set_shapes(lane.ptr,i,ids.ctypes.data,len(ids),s['pickup_range'])
    assert not api.set_scenario(lane.ptr,i,0)
    assert not api.set_motion(lane.ptr,i,g.seed,s['enemy_speed'],s['enemy_health'])
    assert not api.setup_sick(lane.ptr,i,s['projectiles_on_death'],0,s['piercing_damage'])
    del battle.owner
    assert all(k==SLING for k,t in b.weapons)
    assert b.primitive==3*(len(b.weapons)-1) and not battle.stats['piercing']
    n=b.items.get(MED,0);rng=Random(f'medical/{g.seed}/{battle.wave}')
    dims=battle.state['arena']
    coords=np.array([[rng.uniform(80,dims[k]-80) for k in ('width','height')] for _ in range(n)],'d')
    assert api.setup_dex(lane.ptr,i,n,battle.stats['engineering'],coords.ctypes.data)==0

class Engine(a.Engine):
    dex=False
    def wave(self,games,w,learn):
        assert not learn
        info=[dict(pct=g.battle.stats['percent_damage'],turrets=g.build.items.get(MED,0)) for g in games]
        steps=super().wave(games,w,False)
        for lane,start,n in self.blocks:
            for i in range(n):
                z=np.empty(3,np.int32);api.dex_counts(lane.ptr,i,z.ctypes.data)
                v=games[start+i].log[-1];v.update(info[start+i])
                v.update(zip(('stone_hits','bounces','turret_hp'),map(int,z)))
                if self.dex:
                    assert 0<=z[1]<=z[0] and (v['turrets'] or not z[2])
                    api.stone_counts(lane.ptr,i,z.ctypes.data)
                    v.update(zip(('fired','long_redirects','expired'),map(int,z)))
                    assert v['stone_hits']-v['bounces']<=v['fired'] and v['bounces']<=4*v['fired']
                    assert v['long_redirects']<=v['stone_hits'] and v['expired']<=v['fired']
                else:assert not z.any()
        return steps
    @torch.no_grad()
    def menus(self,games,learn):
        assert not learn
        if not self.dex:return super().menus(games,False)
        while True:
            todo=[g for g in games if g.phase not in ('done','combat')]
            if not todo:return
            x=np.zeros((len(todo),6,100),'f');mask=np.ones((len(todo),6),bool)
            choices=[];orders=[]
            for i,g in enumerate(todo):
                order=None if g.policy=='stock' else guide.offer_plan(g.menu)
                if order and order.merge>=0:guide.combine(g,order)
                orders.append(order)
                ids,features=m.old_offers(g.menu)
                choices.append(ids);x[i,:len(ids)]=features;mask[i,:len(ids)]=False
            pred=self.shop(torch.from_numpy(x).cuda(),torch.from_numpy(mask).cuda()).cpu().numpy()
            assert np.isfinite(pred).all()
            self.menu_calls+=len(todo)
            for i,g in enumerate(todo):
                menu=g.menu;ids=choices[i]
                options=ids;scores=pred[i].copy()
                # The legacy upgrade reroll is an external legal rule, not a masked network label.
                if menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
                    options=ids+[4];scores[len(ids)]=0
                order=orders[i]
                choice=guide.choose(menu,options,scores[:len(options)],order)
                assert choice in options and menu.mask()[choice]
                if choice<4 and menu.cards[choice]['kind']=='item':
                    k=menu.cards[choice]['id']
                    assert m.ITEMS[k]['unlocked'] and k not in guide.AVOID
                assert g.step(choice)==0
                if order:
                    assert choice==order.index and tuple(sorted(t for k,t in g.build.weapons))==order.final
                    assert g.events[-1]['cost']==order.price and g.build.cash>=0
                g.menu_calls+=1
                assert g.menu_calls<2000


def summary(rows):
    q=metrics(rows)
    q['medical_bought_or_taken']=sum(x['items'].get(MED,0) for x in rows)
    q['w12']=sum(x['wave']>12 for x in rows)
    for key in ('bounces','stone_hits','turret_hp'):
        q[key]=sum(w[key] for x in rows for w in x['waves'])
    for w in (6,9,11,17):
        z=[x['waves'][w-1] for x in rows if x['wave']>=w]
        if not z:continue
        q['wave'+str(w)]=dict(n=len(z),six=sum(len(y['tiers'])==6 for y in z),
             **{k:mean(y['stats'][k] for y in z) for k in ('max_hp','lifesteal','ranged_damage','armor','attack_speed')},
             percent_damage=mean(y['pct'] for y in z),leech=mean(y['leech_hp'] for y in z),
             enemy_damage=mean(y['damage']-y['drain_hp'] for y in z),kills=mean(y['kills'] for y in z))
    return q

def main(smoke):
    init()
    j.Worker.start=launch
    ids=list(range(95910001,95910009) if smoke else range(95810001,95810033))
    if not smoke:
        OUT.mkdir(exist_ok=False)
        r.save(OUT/'manifest.json',dict(url='https://brotatodex.com/character/character_sick',guide=sha(ROOT/'target/sick-dex-949.html'),
           checkpoint=SHA,dll=sha(lib.DLL),pins={k:sha(HERE/k) for k in ('dex_trial.py','dexguide.py','dex.cpp','stone.inc','smg.inc')},
           unlocked=[SLING,MED],locked=['item_whetstone'],seeds=ids,updates=0,mpc=False,fallback=False))
    e=Engine(len(ids));transfer(e.parts,r.weights(STATE))
    reports={};arms=[]
    try:
        for arm in ('smg','dex'):
            e.dex=arm=='dex'
            if e.dex:
                gear.TARGET['sick']={SLING:6}
                j.new=opening
                m.ALL[MED]=m.convert(m.ITEMS[MED])
                for phase in ('shop','item_found'):
                    if not any(c['id']==MED for c in m.POOL[phase,1]):m.POOL[phase,1].append(m.ALL[MED])
            start=e.count()
            games=e.play(ids,arm,False,until=4 if smoke else 20)
            rows=[record(g) for g in games]
            assert e.count()-start==sum(x['ticks'] for x in rows) and not e.override
            assert [g.seed for g in games]==ids
            assert all(not g.build.items.get('item_whetstone') and all(k==(SLING if e.dex else gear.SMG) for k,t in g.build.weapons) for g in games)
            if e.dex:assert sum(w['bounces'] for x in rows for w in x['waves'])>0
            if smoke:
                if e.dex:
                    stats={k:sum(w[k] for x in rows for w in x['waves']) for k in ('fired','stone_hits','bounces','long_redirects','expired')}
                    print('Physical Slingshot',stats)
                    assert stats['long_redirects'] and stats['expired']
                continue
            r.save(OUT/(arm+'.json'),rows)
            reports[arm]=summary(rows);arms.append(rows)
            print(arm,reports[arm],flush=True)
    finally:e.close()
    if smoke:
        print('Four-wave integration passed; both families, same weights, max delta',e.max_delta)
        return
    for name,w in [('wins',20),('w11',11),('w17',17)]:
        def ok(g):return g['outcome']!='death' if w==20 else g['wave']>w
        gained=sum(ok(b) and not ok(a) for a,b in zip(*arms))
        lost=sum(ok(a) and not ok(b) for a,b in zip(*arms))
        n=gained+lost
        reports[name]=dict(gained=gained,lost=lost,p=min(1.,2*sum(comb(n,i) for i in range(min(gained,lost)+1))/2**n))
    r.save(OUT/'summary.json',reports)
    print('Done:',reports['wins'])
if __name__=='__main__':
    assert sys.argv[1:] in (['--smoke'],['--paired'])
    main(sys.argv[1]=='--smoke')
