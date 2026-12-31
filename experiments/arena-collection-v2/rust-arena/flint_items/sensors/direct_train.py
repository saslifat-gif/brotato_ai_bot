"""10M active decisions. Direct-context MPC; frozen Sensor v2 and Blue10."""
import math,time
from contextlib import contextmanager
import engine as sensors
from features import *
from build_direct import T
from mpc_train import metrics,play,reward

OUT=ROOT/'runs/flint-direct-87610001'
VALOUT=ROOT/'runs/flint-direct-validation-87710001'
START,TEST,CHECK=87610001,87710001,87910001
GOAL=10_000_000
PLANNER=T/'planner.dll'
PINS={k:v for k,v in p.PINS.items() if k!='transformer.pt'}
PINS['forecast-v2.pt']=digest(sensors.OUT/'forecast-v2.pt')
NAMES=p.NAMES+['survival','charge','melee_window','pickup']
DEFAULT=np.r_[p.DEFAULT,1.,.95,.36,1.]
LOW=np.r_[p.LOW,.20,.15,.04,.15]
HIGH=np.r_[p.HIGH,2.3,3.,.9,2.3]

def name(v):return dict(zip(NAMES,map(float,v)))

def pins():
    paths=[PLANNER,DLL,HERE/'direct.c',HERE/'build_direct.py',Path(__file__),HERE/'features.py',
       HERE/'engine.py',HERE/'sensors.cpp',HERE.parent/'mpc_train.py',HERE.parent/'market.py',
       HERE.parent/'blue10.py',HERE.parent/'attention.py',sensors.OUT/'package.json']
    return {f.name:digest(f) for f in paths}

def functions(api):
    for k,params,ret in [('bind_rows',[P,P,P,I],None),('release_rows',[],I),
                         ('enriched_calls',[],ct.c_longlong),('path_score',[I],ct.c_float),
                         ('set_costs',[P],None),('observe_live',[P,I,P,P,P,P],None)]:
        f=getattr(api,k);f.argtypes=params;f.restype=ret
    return api

class Controller(sensors.Engine):
    def planner(self,games,w):
        cfg=np.ascontiguousarray([self.setting(x,w) for x in games],dtype='d')
        params=np.array([x.costs for x in games],dtype='f')
        assert params.shape==(len(games),10) and np.isfinite(params).all()
        weights=params[:,:6].copy(order='C')
        extra=params[:,6:].copy(order='C')
        self.count=np.zeros((len(games),5),np.uint64)
        self.audit=np.zeros((len(games),2),np.uint64)
        assert self.gpu.array.shape[1]==1450 and self.gpu.array.flags.c_contiguous
        def decide(lane,a,k,adj,draw,rec,force):
            obs=self.gpu.array.ctypes.data+4*a*FULL
            ptr=weights.ctypes.data+24*a
            lane.live.bind_rows(ptr,obs,extra.ctypes.data+16*a,k)
            try:
                err=sensors.lib.plan_plus(lane.ptr,k,adj,draw,rec,force,cfg.ctypes.data+48*a,
                    ptr,lane.set,self.count.ctypes.data+40*a,self.audit.ctypes.data+16*a,obs)
            finally:
                fault=lane.live.release_rows()
            if err or fault:raise RuntimeError(('plan_plus',err,fault))
        return decide
    def combat(self,games,w,**kwargs):
        before=sum(lane.live.enriched_calls() for lane in self.lanes)
        rows,samples=super().combat(games,w,**kwargs)
        actual=sum(lane.live.enriched_calls() for lane in self.lanes)-before
        assert actual==sum(row['ticks'] for row in rows),(w,actual)
        return rows,samples

@contextmanager
def direct(n):
    with patch.object(p,'T',T),patch.object(p,'DLL',PLANNER),patch.object(sensors,'Engine',Controller),sensors.session(n,loader) as e:
        for lane in e.lanes:functions(lane.live)
        assert all(isinstance(z.jepa,Forecast) and not any(v.requires_grad for v in z.jepa.parameters()) for z in e.models.values())
        yield e

def fixed_path():
    # Isolate score changes at the native planner, without neural output.
    api=functions(ct.CDLL(str(PLANNER)))
    knobs=DEFAULT.astype('f')
    obs=np.zeros(FULL,'f');s=obs[1370:]
    s[:17]=[.6,30,3,.2,.1,0,6,22,180,0,1,40,6,1,120,0,0]
    frame=np.array([[650,600,1400,1200,18,30,450,0,6,45],[1,780,600,0,0,20,10,18,0,0]],'f')
    header=np.zeros(5,'f')
    def score(direction=4):
        api.bind_rows(knobs.ctypes.data,obs.ctypes.data,knobs[6:].ctypes.data,1)
        api.set_costs(knobs.ctypes.data)
        api.observe_live(frame.ctypes.data,len(frame),header.ctypes.data,obs.ctypes.data,obs[1296:].ctypes.data,obs[1360:].ctypes.data)
        v=api.path_score(direction)
        assert api.release_rows()==0 and v>=0 and math.isfinite(v)
        return v
    base=score();result={'base':base}
    for i,key,v,sign in [(0,'low_hp',.12,1),(2,'armor',14,-1),(3,'dodge',.6,-1),(4,'lifesteal',.3,-1),
                           (5,'immune',.43,-1),(7,'weak_weapon',5,1),(9,'cooldown',.7,1)]:
        original=s[i];s[i]=v;result[key]=score();s[i]=original
        assert (result[key]-base)*sign>1e-5,(key,result)
    for i,k,v in [(7,'high_enemy_hp',100),(8,'charging',1)]:
        original=frame[1,i];frame[1,i]=v;result[k]=score();frame[1,i]=original
        assert result[k]>base
    for k,typ in [('material',4),('fruit',5),('crate',6)]:
        frame[1]=[typ,845,600,0,0,16,typ-4,0,0,0]
        result[k]=[score(4),score(3)]
        assert result[k][0]<result[k][1]
    print('PASS: fixed-path sensitivity | HP, armor, dodge, lifesteal, immunity, weapon damage, cooldown, enemy HP, charge, material, fruit, crate')
    return result

@torch.no_grad()
def check():
    evidence=fixed_path()
    with direct(12) as e:
        def wave(params):
            games=[p.game(CHECK+i,c) for i in range(6) for c in params]
            rows,_=e.combat(games,1)
            return rows
        x=wave([LOW,HIGH]);y=wave([HIGH,LOW])
        assert x[::2]==y[1::2] and x[1::2]==y[::2] and x[::2]!=x[1::2]
        print('PASS: 12/12 records matched after reversing lane assignments, direct callback for every tick')
    return evidence

def train(e):
    rng=np.random.default_rng(START)
    center=np.log(DEFAULT)
    spread=np.full(len(NAMES),.74)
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
        eps=rng.normal(size=(3,len(NAMES)))*spread
        pool=np.vstack([center,center+eps,center-eps])
        if iteration==1:pool[0]=center+rng.normal(size=len(NAMES))*spread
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
        print(f"GEN {iteration:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | D5 default {reports[0]['wins']}/{count}, best {r['wins']}/{count} | best mean wave {r['mean_wave']:.2f} | damage {r['mean_damage']:.1f} | income {r['mean_income']:.0f}",flush=True)
        print('Updated MPC:',{k:round(v,3) for k,v in info['center'].items()},'|',round(steps/info['elapsed']),'steps/s',flush=True)
    save(OUT/'training.json',history)
    # Lock the final smoothed estimate, never choose settings using the test.
    save(OUT/'locked.json',dict(costs=name(np.exp(center)),steps=steps,iterations=iteration,frozen=PINS))
    return np.exp(center)


@torch.no_grad()
def main():
    print('MPC DIRECT | Sensor v2 | Loud Ghost Flint D5 | 10,000,000 active steps')
    print('Frozen networks | 10 search costs | 256 validation per generation | 1000 final')
    assert torch.cuda.is_available()
    torch.manual_seed(START)
    evidence=check()
    if '--check' in sys.argv:return
    OUT.mkdir(exist_ok=False)
    save(OUT/'manifest.json',dict(training=START,validation=TEST,testing=87810001,goal=GOAL,
        default=name(DEFAULT),lower=name(LOW),upper=name(HIGH),frozen=PINS,hashes=pins(),
        probes=evidence,method='paired log-space cross-entropy, top 3 of 8',fallback=False))
    with direct(128) as e:
        candidate=train(e)
        if candidate is not None:
            print('Search complete. Validation selects the final planner, not the search mean.')
            print('Maximum CUDA graph error',e.max_delta)
if __name__=='__main__':main()
