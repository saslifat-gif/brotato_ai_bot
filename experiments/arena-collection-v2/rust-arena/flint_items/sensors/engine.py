"""Process-local adapter; never loaded by the active search/validation or game."""
import sys,ctypes as ct
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import mpc_train as p
from mpc_train import ft,tx,g,m,sw,digest,save,torch,runner
ROOT=HERE.parents[1]
DLL=ROOT/'target/sensors8751/sensors.dll'
OUT=ROOT/'runs/flint-sensors-87510001'
START=ft.START
CHECK=87510001
FULL=1450
FIELDS='hp_fraction max_hp armor dodge lifesteal immunity_sec weapons damage reach cooldown_sec ready_fraction attack_speed wave roster pickup_range vx vy visible charging nearest_hp nearest_damage materials fruits crates indicators hidden'.split()
DIRECTION='damage_threat enemy_hp_threat warning materials fruit crate'.split()
assert len(FIELDS)+9*len(DIRECTION)==FULL-1370
P=ct.c_void_p
I=ct.c_int
lib=ct.CDLL(str(DLL))
for name,args in dict(observe_plus=[P,I,P],steer_plus=[P,I,P,P,P],labels=[P,I,I,I,P,P],
                       describe_live=[P,I,P,P,P,P],revise_live=[I,P],plan_plus=[P,I]+[P]*10).items():
    fun=getattr(lib,name);fun.argtypes=args;fun.restype=None if name in ('observe_plus','steer_plus') else I

def inference(model,rows):
    x,h,n=tx.inputs(rows)
    base=rows[:,1360:1370]
    short=12*model.model(x,h).sigmoid()
    draft=tx.live_refiner.proposal(base,short)
    forecast=model.jepa
    if isinstance(forecast,tx.ActionForecast) and not hasattr(forecast,'context_version'):
        z=forecast.predict(x,h,n)
    else:z=forecast.predict(x,h,n,rows[:,1370:])
    _,risk=model.refiner(z,draft,x,n,forecast.readout)
    return short+8*(risk-risk[:,:1])

class Engine(p.Engine):
    def guide(self,games,w,obs,adj):
        steer=super().guide(games,w,obs,adj)
        if not self.collect:return steer
        valid=np.zeros(len(games),np.int32)
        y=np.empty((len(games),9,4,12),np.float32)
        seeds=np.array([x.seed for x in games])
        bins={a:[] for _,a,k in self.blocks}
        self.records.append(bins)
        def wrapper(lane,a,k):
            err=lib.labels(lane.ptr,k,a+11*w,36,valid.ctypes.data+4*a,y.ctypes.data+4*432*a)
            if err:raise RuntimeError(('labels',err))
            idx=valid[a:a+k].nonzero()[0]+a
            if len(idx):bins[a].append((obs[idx],y[idx],seeds[idx]))
            steer(lane,a,k)
        return wrapper
    def planner(self,games,w):
        cfg=np.array([self.setting(x,w) for x in games],'d')
        weights=np.array([x.costs for x in games],np.float32)
        assert weights.shape==(len(games),6)
        self.count=np.zeros((len(games),5),np.uint64)
        self.audit=np.zeros((len(games),2),np.uint64)
        def decide(lane,a,k,adj,draw,rec,force):
            err=lib.plan_plus(lane.ptr,k,adj,draw,rec,force,cfg.ctypes.data+48*a,
                weights.ctypes.data+24*a,lane.set,self.count.ctypes.data+40*a,self.audit.ctypes.data+16*a,
                self.gpu.array.ctypes.data+4*a*FULL)
            if err:raise RuntimeError(('plan_plus',err))
        return decide

@contextmanager
def session(n,loader=None,collect=False):
    # Keep all Lane/Pool operations in one DLL; mutable MPC is still one copy/worker.
    g.setup()
    for k in ('create','destroy','start','tick','result','configure','counters','choose'):
        orig=getattr(m.lib,k);fn=getattr(lib,k);fn.restype=orig.restype;fn.argtypes=orig.argtypes
    assert lib.tests()==0
    lib.observe=lib.observe_plus
    lib.steer=lib.steer_plus
    shop_rows=[]
    original=runner.offers
    def capture(menu):
        ids,rows=original(menu)
        if collect:shop_rows.extend(rows)
        return ids,rows
    def load(updated):
        assert updated and runner.D==p.CK
        model,shop,parts=tx.load_policy(True)
        if loader is None:
            assert collect
            model.jepa=parts['forecast']=ft.reload(p.CK)
        else:
            model.jepa,shop=loader(shop)
            parts['forecast']=model.jepa;parts['shop']=shop
        return model,shop,parts
    with ExitStack() as stack:
        for obj,name,value in [(m,'lib',lib),(m.native,'native',lib),(m.batch,'native',lib),
                (m.guide,'lib',lib),(m.route,'route',lib),(m.batch,'Lanes',p.Worker),
                (m.batch,'WIDTH',FULL),(m.guide,'WIDTH',FULL),(m.batch,'cost',inference),
                (runner,'policies',load),(runner,'D',runner.D),(runner,'offers',capture)]:
            stack.enter_context(patch.object(obj,name,value))
        with torch.no_grad():engine=Engine(n,6,{'loud':p.CK})
        engine.records=[];engine.shop=shop_rows;engine.collect=collect
        try:yield engine
        finally:engine.close()

@torch.no_grad()
def collect():
    OUT.mkdir(exist_ok=False)
    # All calibration campaigns are from an existing training partition, never
    # Match 046, the 256 validation seeds or the 1000 final seeds.
    seeds=list(range(START,START+64))
    assert set(seeds)<=set(sw.read(ft.OUT/'batch-01/checkpoint.json')['seeds'])
    print('Sensors v2 | frozen calibration on 64 training seeds | no optimizer')
    with session(64,collect=True) as engine:
        (rows,),steps=p.play(engine,seeds,[p.DEFAULT],0,'CALIBRATION')
        save(OUT/'episodes.json',rows)
        records=[item for wave in engine.records for b in wave.values() for item in b]
        x,y,s=[np.concatenate(z) for z in zip(*records)]
        tokens=np.asarray(engine.shop,dtype='f')
        assert x.shape==(len(s),FULL) and y.shape==(len(s),9,4,12) and tokens.shape[1]==100
        assert set(s)==set(seeds) and len(s)>=4096
        assert all(np.isfinite(z).all() for z in (x,y,tokens))
        np.savez(OUT/'calibration.npz',x=x,y=y,seed=s,shop=tokens)
        save(OUT/'collection.json',dict(training_partition=seeds,states=len(s),labels=9*len(s),
             shop_rows=len(tokens),replay_calls=steps,calls=p.metrics(rows),frozen=p.PINS,optimizer_updates=0,
             dll=digest(DLL),archive=digest(OUT/'calibration.npz'),layout=FIELDS,directional=DIRECTION,
             fallback=False,source={k:digest(HERE/k) for k in ('sensors.cpp','engine.py','build.py')}))
        print('Calibration complete',len(s),'states',len(tokens),'shop offers',flush=True)
if __name__=='__main__':collect()
