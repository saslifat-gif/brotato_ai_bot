"""Offline, derivative-free fitting of six costs inside plan.c. No neural updates."""
from contextlib import contextmanager
from unittest.mock import patch
import shutil,time,math,sys
from statistics import mean
import numpy as np
import ctypes as ct
import attention10 as ft
from attention10 import tx,g,m,D,runner,torch,sw,digest,save
from mpc_build import T,M
OUT=D.parent/'runs/flint-mpc-87010001'
CK=ft.OUT/'batch-06'
MET=sw.read(CK/'checkpoint.json')
PINS=MET['hashes']
assert (ft.OUT/'STOP').is_file() and MET['steps']==5638344
START,TEST,CHECK=87010001,87110001,87210001
GOAL=10_000_000
NAMES=['search_trigger','override_cost','proposal_cost','crowd_cost','wall_cost','turn_cost']
DEFAULT=np.array([1.4,.55,.18,.12,1.,.10])
LOW=np.array([.15,.06,.015,.02,.25,.01])
HIGH=np.array([3.5,1.8,.65,.60,3.,.45])
P=ct.c_void_p
DLL=T/'planner.dll'
DISPATCH=T/'dispatch.dll'
class Worker(m.Lanes):
    def __init__(self,n,worker):
        self.n=n
        name=T/f'planner-{worker}.dll'
        if not name.exists():shutil.copyfile(DLL,name)
        assert digest(name)==digest(DLL)
        self.live=lib=ct.CDLL(str(name))
        self.set=ct.cast(lib.set_costs,P)
        cb=(P*3)(*[ct.cast(getattr(lib,k),P) for k in ('observe_live','pressure','choose_live')])
        dirs=np.array([m.native.ACTION_VECTORS[i] for i in range(9)],'d')
        self.ptr=m.native.native.create(n,dirs.ctypes.data,cb)
        if not self.ptr:raise MemoryError('pool')

class Engine(g.Collector):
    def planner(self,games,w):
        cfg=np.array([self.setting(x,w) for x in games],'d')
        weights=np.array([x.costs for x in games],np.float32)
        assert weights.shape==(len(games),6) and np.isfinite(weights).all()
        self.count=np.zeros((len(games),5),np.uint64)
        self.audit=np.zeros((len(games),2),np.uint64)
        def decide(lane,a,k,adj,draw,rec,force):
            err=m.lib.run_mpc(lane.ptr,k,adj,draw,rec,force,cfg.ctypes.data+48*a,
                 weights.ctypes.data+24*a,lane.set,self.count.ctypes.data+40*a,self.audit.ctypes.data+16*a)
            if err:raise RuntimeError(('run_mpc',err))
        return decide
    def combat(self,games,w,**kwargs):
        rows,z=super().combat(games,w,**kwargs)
        for x,q,trace in zip(games,rows,self.audit):
            assert int(trace[0])==int(q['ticks'])
            x.routes[-1].update(mpc_calls=int(trace[0]),mpc_changes=int(trace[1]))
        return rows,z

@contextmanager
def changed():
    lib=ct.CDLL(str(DISPATCH))
    for k in ('create','destroy','start','observe','tick','result','configure','counters','choose','steer'):
        src=getattr(m.lib,k);fn=getattr(lib,k)
        fn.argtypes=src.argtypes;fn.restype=src.restype
    lib.run_mpc.argtypes=[P,ct.c_int]+[P]*9
    lib.run_mpc.restype=ct.c_int
    assert lib.tests()==0
    with patch.object(m,'lib',lib),patch.object(m.native,'native',lib),patch.object(m.batch,'native',lib), \
        patch.object(m.guide,'lib',lib),patch.object(m.route,'route',lib),patch.object(m.batch,'Lanes',Worker):
        yield

@contextmanager
def session(n,stock=False):
    def factory(updated):
        assert updated and runner.D==CK
        model,shop,parts=tx.load_policy(True)
        model.jepa=parts['forecast']=ft.reload(CK)
        assert all(not p.requires_grad for net in parts.values() for p in net.parameters())
        return model,shop,parts
    with patch.object(runner,'policies',factory),patch.object(runner,'D',runner.D):
        engine=(g.Collector if stock else Engine)(n,6,{'loud':CK})
    try:
        assert len({l.live._handle for l in engine.lanes})==6
        yield engine
    finally:engine.close()

def game(seed,costs):
    x=g.campaign(seed)
    x.costs=costs
    return x

@torch.no_grad()
def check():
    g.setup()
    def run(engine,costs):
        games=[game(CHECK+i,costs) for i in range(12)]
        q,_=engine.combat(games,1)
        return q,[(x.routes[0]['redirect'],x.routes[0]['crowded_redirect']) for x in games]
    with session(12,True) as e:a=run(e,DEFAULT)
    with changed(),session(12) as e:
        b=run(e,DEFAULT)
        print('Original vs rebuilt default:',sum(u==v for u,v in zip(a[0],b[0])),'/ 12')
        if a!=b:
            print([{k:(x[k],y[k]) for k in x if x[k]!=y[k]} for x,y in zip(a[0],b[0]) if x!=y][:1])
            raise AssertionError('MPC parity')
        c=run(e,LOW)
        assert c!=b
        assert run(e,DEFAULT)==a
        print('MPC costs affect movement; reset reproduces every original opening.')
def metrics(rows):
    report=g.report(rows)
    report.pop('per_wave')
    report.update({k:sum(w[k] for r in rows for w in r['waves']) for k in ('mpc_calls','mpc_changes')})
    assert report['mpc_calls']==report['moves']==report['calls']
    return report

def reward(row):
    # Full campaigns dominate. Shaping prefers progression, then gross material
    # income, with a small damage-rate penalty rather than penalizing long runs.
    return (float(row['outcome']!='death')+.30*row['wave']/20+
            .06*min(row['income']/4000,1)-.04*min(1440*row['damage']/max(1,row['ticks'])/60,1))

def name(v):return dict(zip(NAMES,map(float,v)))

def play(e,ids,choices,offset,tag):
    games=[game(seed,v) for seed in ids for v in choices]
    def display(msg,*args,**kwargs):
        if tag.startswith('MPC TRAIN') and isinstance(msg,str):
            msg=msg.replace('test steps','MPC training decisions')
        print(msg,*args,**kwargs)
    with patch.object(g.t,'print',display,create=True):
        rows,n=g.t.play(e,games,False,offset,tag)
    assert n==sum(x['ticks'] for x in rows)
    g.b.joblib.verify(rows)
    sets=[rows[i::len(choices)] for i in range(len(choices))]
    assert all([x['seed'] for x in subset]==ids for subset in sets)
    return sets,n

def train(e):
    rng=np.random.default_rng(START)
    center=np.log(DEFAULT)
    spread=np.full(6,.74)
    steps=next_seed=iteration=campaigns=shops=0
    history=[]
    clock=time.monotonic()
    while steps<GOAL:
        if (OUT/'STOP').exists():
            print('Stopped at generation boundary.');return None
        iteration+=1
        folder=OUT/f'gen-{iteration:02}'
        folder.mkdir()
        count=16 if not steps else min(16,max(6,math.ceil((GOAL-steps)*campaigns/(steps*8))))
        ids=list(range(START+next_seed,START+next_seed+count))
        assert ids[-1]<TEST
        next_seed+=count
        # Paired antithetic exploration + incumbent and original anchors.
        eps=rng.normal(size=(3,6))*spread
        pool=np.vstack([center,center+eps,center-eps])
        if iteration==1:pool[0]=center+rng.normal(size=6)*spread
        pool=np.clip(pool,np.log(LOW),np.log(HIGH))
        choices=[DEFAULT,*np.exp(pool)]
        print(f'Generation {iteration:02} | {steps:,} / {GOAL:,} | 8 planner settings x {count} matched starts',flush=True)
        sets,n=play(e,ids,choices,steps,f'MPC TRAIN {iteration:02}')
        save(folder/'episodes.json',sets)
        reports=[metrics(rows) for rows in sets]
        scores=np.asarray([[reward(z) for z in rows] for rows in sets])
        advantage=(scores-scores[0]).mean(1)
        # Cross-entropy method in log space, with a minimum exploration scale.
        elite=np.argsort(-advantage,kind='stable')[:3]
        logbest=np.log(np.asarray(choices)[elite])
        center=.38*center+.62*logbest.mean(0)
        spread=np.maximum(.16,.48*spread+.52*logbest.std(0))
        steps+=n;campaigns+=len(ids)*len(choices)
        shops+=sum(r['shop_calls'] for r in reports)
        assert n==sum(r['mpc_calls'] for r in reports)
        best=int(elite[0]);r=reports[best]
        info=dict(iteration=iteration,steps=steps,goal=GOAL,training_seeds=ids,campaigns=campaigns,
            shop_calls=shops,mpc_calls=steps,choices=[name(c) for c in choices],reports=reports,
            advantage=advantage.tolist(),elite=elite.tolist(),center=name(np.exp(center)),spread=spread.tolist(),
            frozen=PINS,elapsed=time.monotonic()-clock,fallback=False)
        history.append(info)
        save(folder/'checkpoint.json',info)
        save(OUT/'progress.json',dict(phase='training',checkpoint=folder.name,**info))
        print(f"GEN {iteration:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | D5 original {reports[0]['wins']}/{count}, best {r['wins']}/{count} | best mean wave {r['mean_wave']:.2f} | damage {r['mean_damage']:.1f} | income {r['mean_income']:.0f}",flush=True)
        print('Updated MPC:',{k:round(v,3) for k,v in info['center'].items()},'|',round(steps/info['elapsed']),'steps/s',flush=True)
    save(OUT/'training.json',history)
    # Lock the final smoothed estimate, never choose settings using the test.
    save(OUT/'locked.json',dict(costs=name(np.exp(center)),steps=steps,iterations=iteration,frozen=PINS))
    return np.exp(center)

def test(e,candidate):
    print('FROZEN TEST | default vs learned MPC | 64 independent paired campaigns',flush=True)
    ids=list(range(TEST,TEST+64))
    (a,b),steps=play(e,ids,[DEFAULT,candidate],0,'MPC TEST')
    save(OUT/'paired-episodes.json',[a,b])
    old,new=metrics(a),metrics(b)
    gained=sum(x['outcome']=='death' and y['outcome']!='death' for x,y in zip(a,b))
    lost=sum(x['outcome']!='death' and y['outcome']=='death' for x,y in zip(a,b))
    d=gained+lost
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(gained,lost)+1))/2**d)
    save(OUT/'evaluation.json',dict(original=old,learned=new,seeds=ids,calls=steps,gained=gained,lost=lost,
        paired_p=p,locked=digest(OUT/'locked.json'),fallback=False,frozen=PINS,max_delta=float(e.max_delta)))
    for title,r in [('Default',old),('Learned',new)]:
        print(f"{title}: {r['wins']}/64, mean wave {r['mean_wave']:.2f}, damage {r['mean_damage']:.1f}, income {r['mean_income']:.0f}")
    print(f'Paired gain {gained} loss {lost}, p={p:.4g}. No live change.')
    progress=sw.read(OUT/'progress.json')
    progress['phase']='done'
    save(OUT/'progress.json',progress)

@torch.no_grad()
def main():
    print('LOUD + GHOST FLINT | D5 | MPC cost optimization | 10,000,000 active decisions')
    print('Frozen Transformer batch 06, movement, refiner and shop. Offline only.')
    assert torch.cuda.is_available()
    torch.manual_seed(START)
    check()
    if '--check' in sys.argv:return
    OUT.mkdir(exist_ok=False)
    sources=[DLL,DISPATCH,T/'planner.c',M/'mpc/plan.c',M/'rounded.c',M/'rounded.dll',
        D/'mpc_build.py',D/'mpc_dispatch.cpp',D/'gather.cpp',D/'items.cpp',D/'turn.cpp',D/'route.cpp',
        D/'combat.cpp',D/'market.py',D/'blue10.py',D/'attention.py',D/'mpc_train.py']
    save(OUT/'manifest.json',dict(goal=GOAL,training=START,testing=TEST,default=name(DEFAULT),lower=name(LOW),
        upper=name(HIGH),method='paired log-space cross-entropy, top 3 of 8',frozen=PINS,transformer=CK.name,
        hashes={p.name:digest(p) for p in sources},fallback=False))
    with changed(),session(128) as e:
        candidate=train(e)
        if candidate is not None and not (OUT/'STOP').exists():test(e,candidate)
if __name__=='__main__':main()
