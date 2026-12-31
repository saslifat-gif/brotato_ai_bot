"""Offline D5 campaigns. All interventions use the same shared model and shop."""
from model import *
from compile import profiles
import ctypes as ct,json,time,math,random
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
P=ct.c_void_p;I=ct.c_int
api=ct.CDLL(str(T/'arena.dll'))
rust=ct.CDLL(str(T/'fork.dll'))
STAGES='prior actor forecast refiner route pressure passive collector charge_veto safeguard choice emergency'.split()
ARMS='baseline avoid cautious aggressive q_only joint'.split()
def ident(t):
    n=5381
    for char in t:n=(33*n+ord(char))&0xffffffff
    return n
profile,=(ROOT.parent/'live-team/marathon/fresh/profile/Brotato').glob('*/save_v3_0.json')
save=r.read(profile)
ROSTER=['sick']
raw_flags=m.flags
KB=m.BUFFS.index('knockback')
def bounded_flags(b):
    v=raw_flags(b)
    assert b.build.allowed=={gear.SMG:6} and 1<=len(b.build.weapons)<=6
    assert all(k==gear.SMG for k,t in b.build.weapons)
    before=v[KB]
    v[KB]=profiles.bound(*b.build.weapons[0],before)
    assert v[KB]==max(0,before)
    b.applied_kb=(int(before),int(v[KB]))
    return v
def init():
    assert pins()==r.read(T/'pins.json') and ROSTER==['sick']
    assert ident('character_sick') in save['characters_unlocked'] and ident(gear.SMG) in save['weapons_unlocked']
    assert gear.TARGET['sick']=={gear.SMG:6}
    m.flags=bounded_flags
    for lib,names in [(native.native,'create start tick destroy observe result'),(c.api,'set_shapes set_scenario set_motion')]:
        for name in names.split():
            src=getattr(lib,name);dst=getattr(api,name)
            dst.argtypes=src.argtypes;dst.restype=src.restype
    api.configure.argtypes=[P,I,P,I,P,I];api.counters.argtypes=[P,I,P,I]
    api.setup_sick.argtypes=[P,I,I,I,ct.c_double]
    api.see.argtypes=[P,I,P];api.see.restype=None
    api.audit_bank.argtypes=[P,I,P]
    api.act.argtypes=[P,I,P,P,P,P,P,P,P,P,P,I,I,P,P,P]
    assert api.volume_tests(*map(c.NAMES.index,['charger','bruiser','baby_alien']))==0
    for k in 'tests attack_tests motion_tests cadence_tests sick_tests dex_tests rush_tests'.split():assert getattr(api,k)()==0,k
    native.native=m.lib=api
    m.campaign.Battle=m.Fight;m.campaign.Market=m.Market
    for key,card in m.ITEMS.items():card['unlocked']=ident(key) in save['items_unlocked']
    for tier in range(4):
        for phase in ('shop','item_found'):
            m.POOL[phase,tier]=[card for key,card in m.ALL.items() if card['tier']==tier and
                m.ITEMS[key]['unlocked'] and (phase=='shop' or m.ITEMS[key]['loot']) and
                not card['delta']['bounce']]
        m.POOL['upgrade',tier]=[v for v in m.POOL['upgrade',tier] if ident(v['id'].rsplit('_',1)[0]) in save['upgrades_unlocked']]
        assert m.POOL['upgrade',tier]
    torch.manual_seed(96110001)
    torch.backends.cuda.matmul.allow_tf32=False
    print('D5 mechanics passed. Supported unlocked adapters',ROSTER,'| no MPC / fallback',flush=True)

class Build(m.Build):
    def guns(self):
        out=super().guns()
        for i,g in enumerate(out):
            if g['kind']==4:
                a=self.effective()['attack_speed'];base=(55,52,50,48)[g['tier']]
                f=max(2,math.floor(base/(1+a/100) if a>=0 else base*(1-a/100)))
                g.update(cooldown_frames=f,cooldown_seconds=f/60)
        return out
def opening(seed,arm):
    k=ROSTER[(seed-1)%len(ROSTER)]
    g=gear.Game(k,seed)
    b=g.build;b.__class__=Build
    b.scaling=[];b.speed_limit=10**6;b.legendary=0;b.offers=Counter();b.next_stats=Counter()
    b.anvil=random.Random(f'anvil/{seed}');b.totals=Counter()
    if b.trait==1:b.stats.update(lose_hp_per_second=1,drain=1)
    assert b.cash==30 and b.danger==5 and all(ident(t) in save['weapons_unlocked'] for t,_ in b.weapons)
    g.battle=m.Fight(b,1,seed);g.arm=arm;g.menu_calls=0
    g.counts=np.zeros(50,'int64')
    return g

class Worker(c.base.PolicyWorker):
    def prepare(self,i,g):
        b=g.battle;s=b.stats
        b.spawns,horde=c.schedule(c.META,c.profiles,g.seed,b.wave,s['number_of_enemies'])
        b.bosses=sum(e[1]['is_boss'] for e in b.spawns)
        b.state['wave']['is_horde']=horde
        super().start(i,b)
        ids=np.array([c.NAMES.index(q[1]['id']) for q in b.spawns],dtype=np.uint8)
        assert not api.set_shapes(self.ptr,i,ids.ctypes.data,len(ids),s['pickup_range'])
        assert not api.set_scenario(self.ptr,i,0)
        assert not api.set_motion(self.ptr,i,g.seed,s['enemy_speed'],s['enemy_health'])
        if g.build.trait==1:
            assert not api.setup_sick(self.ptr,i,s['projectiles_on_death'],max(0,min(4,s['piercing'])),s['piercing_damage'])
    def outcome(self,i):
        q=self.result(i);a=np.zeros(12,'d')
        assert api.audit_bank(self.ptr,i,a.ctypes.data)==0
        assert q['ticks']==a[8] and q['income']+q['banked']==a[10]
        q.update(zip('enemy_damage healing collected xp_earned hp maxhp kills status ticks drain gross generated'.split(),a.tolist()))
        assert 0<=q['collected']<=q['generated']
        return q

def offset(x,i):return x.ctypes.data+i*x.strides[0]
def audit(counts):
    return {k:dict(changes=int(a),rate=a/max(1,counts[0]),opportunity_rate=b/max(1,counts[1]),
                   lower=int(d),higher=int(e)) for k,(a,b,d,e) in zip(STAGES,counts[2:].reshape(-1,4))}

class Experiment:
    def __init__(self,net,n=128):
        self.net=net;self.n=n;self.gpu=GPU(net,n)
        self.workers=[Worker(math.ceil(n/6),i) for i in range(6)]
        assert len({x.live._handle for x in self.workers})==6
        self.pool=ThreadPoolExecutor(max_workers=6)
        self.taps=[];self.latency=[];self.calls=0;self.shops=0;self.delta=None
    def close(self):
        self.pool.shutdown()
        for w in self.workers:w.close()
    def counter(self):return sum(w.live.policy_calls() for w in self.workers)
    @torch.no_grad()
    def wave(self,games,w,stride):
        n=len(games);assert n<=self.n
        blocks=[]
        for i in range(0,n,self.workers[0].n):
            lane=self.workers[len(blocks)];k=min(n-i,lane.n)
            blocks.append((lane,i,k))
            for j in range(k):lane.prepare(j,games[i+j])
        seeds=[g.seed for g in games]
        ticks=round(24*games[0].battle.state['wave']['duration'])
        rand=np.empty((ticks,n,9),'f')
        for i,seed in enumerate(seeds):
            rand[:,i]=np.random.default_rng(seed*23+w).standard_exponential((ticks,9))
        # Same frozen routing prior, policy callback, collector and shop in every arm.
        styles=np.tile(np.array((10,1.6,0,.6,1,1) if w<=7 else (1,4,25,5,1.25,.62) if w in (9,11,14,16,18,19)
                                else (5.5,2.4,5.2,2.1,1,1),'d'),(n,1))
        arms=np.array([g.arm for g in games],np.int32)
        hold=np.full(n,-1,np.int32);done=np.zeros(n,np.int32);valid=done.copy()
        trace=np.empty((n,16),np.int32);counts=np.zeros((n,50),'int64')
        labels=np.empty((n,10,12),'d')
        x=self.gpu.rows[:n];pred=self.gpu.output[:n]
        buf=np.zeros((24,n,216),'f');hp=np.zeros((ticks,n),'f');avg=np.zeros((n,144),'d')
        def see(v):
            lane,i,k=v
            api.see(lane.ptr,k,offset(x,i))
        def step(v):
            lane,i,k=v
            err=api.act(lane.ptr,k,offset(x,i),offset(pred,i),offset(rand[t],i),offset(styles,i),offset(arms,i),
                offset(hold,i),offset(trace,i),offset(done,i),offset(counts,i),stride,10*(i+w),rust.forks,
                offset(valid,i),offset(labels,i))
            if err:raise RuntimeError((err,w,t))
        before=self.counter()
        for t in range(ticks):
            list(self.pool.map(see,blocks))
            for j,age in enumerate((1,3,6,12,24)):
                x[:,216*(j+1):216*(j+2)]=buf[max(0,t-age)%24] if t else x[:,:216]
            buf[t%24]=x[:,:216]
            hp[t]=x[:,1370];avg[:,:64]+=x[:,1296:1360];avg[:,64:]+=x[:,1370:1450]
            live=n-np.count_nonzero(done)
            start=time.perf_counter_ns();self.gpu.step()
            self.latency.append(((time.perf_counter_ns()-start)*1e-6,live))
            if self.delta is None and t==120:
                obs=torch.from_numpy(x.copy()).cuda()
                ref=self.net.combat(obs[:,:1450])[0]
                self.delta=float((ref-torch.from_numpy(pred[:,18:27]).cuda()).abs().max())
                assert self.delta<.003,self.delta
            list(self.pool.map(step,blocks))
            if stride and valid.any():
                ids=np.flatnonzero(valid)
                self.taps.append((np.array([seeds[i] for i in ids]),arms[ids],x[ids],trace[ids],labels[ids]))
            if done.all():break
        assert done.all() and self.counter()-before==counts[:,0].sum()
        self.calls+=int(counts[:,0].sum())
        for lane,i,k in blocks:
            for j in range(k):
                a=i+j;g=games[a];b=g.build;row=lane.outcome(j)
                assert row['ticks']==counts[a,0]
                h=history(row,hp[:int(row['ticks']),a],g.battle.player['health'])
                g.prior=np.concatenate([avg[a]/row['ticks'],np.arcsinh(h/SCALES)]).astype('f')
                g.counts+=counts[a]
                g.log.append(dict(wave=w,raw_kb=g.battle.applied_kb[0],knockback=g.battle.applied_kb[1],tiers=[t+1 for key,t in b.weapons],power=sum(2**t for key,t in b.weapons),
                    **{k:row[k] for k in 'status ticks hp damage enemy_damage healing drain gross generated collected xp_earned kills'.split()}))
                m.complete(g,row)
    @torch.no_grad()
    def menus(self,games):
        while True:
            todo=[g for g in games if g.phase not in ('done','combat')]
            if not todo:return
            tok=np.zeros((len(todo),6,100),'f');mask=np.ones((len(todo),6),bool)
            options=[]
            for i,g in enumerate(todo):
                ids,v=m.old_offers(g.menu)
                tok[i,:len(ids)]=v;mask[i,:len(ids)]=False;options.append(ids)
            y=self.net.offer(*[torch.from_numpy(v).cuda() for v in (tok,mask,np.stack([g.prior for g in todo]))]).cpu().numpy()
            assert np.isfinite(y).all();self.shops+=len(todo)
            for g,ids,z in zip(todo,options,y):
                menu=g.menu
                if menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
                    z[len(ids)]=0;ids=ids+[4]
                action=prior.rank(menu,ids,z,'shared')
                assert action in ids and menu.mask()[action]
                if action<4 and menu.cards[action]['kind']=='item':assert m.ITEMS[menu.cards[action]['id']]['unlocked']
                assert g.step(action)==0
                g.menu_calls+=1;assert g.menu_calls<2000

    def play(self,pairs,stride=0,until=20):
        games=[opening(*p) for p in pairs];t=time.monotonic()
        last=self.calls;shops=self.shops
        for w in range(1,until+1):
            todo=[g for g in games if g.phase=='combat']
            if not todo:break
            self.wave(todo,w,stride)
            if w in (1,4,6,9,11,14,17,20):
                print('W%02d clear %d/%d | moves %d | dmg %.2f | samples %d | %.1fs'%(w,sum(g.log[-1]['status']!=1 for g in todo),
                      len(games),self.calls-last,np.mean([g.log[-1]['damage'] for g in todo]),sum(len(v[0]) for v in self.taps),time.monotonic()-t),flush=True)
            if w<until:self.menus(todo)
        assert sum(g.menu_calls for g in games)==self.shops-shops
        return [dict(seed=g.seed,arm=ARMS[g.arm],character=g.kind,wave=len(g.log),waves=g.log,counts=g.counts.tolist(),
                     shop_calls=g.menu_calls,win=len(g.log)==20 and g.log[-1]['status'] in (2,3)) for g in games]

if __name__=='__main__':
    init();net=load();e=Experiment(net,27)
    try:
        rows=e.play([(96710001+i,j) for i in range(9) for j in [1,2,3]],10,4)
        print('smoke parity',e.delta,'forks',sum(len(v[0])*9 for v in e.taps))
        print(audit(np.array([g['counts'] for g in rows]).sum(0)))
    finally:e.close()
