"""Read-only native packet adapter for v2. No bridge/control connection."""
from features import *
from collections import deque,Counter
from types import SimpleNamespace as NS
import gzip,math,json,tempfile
sys.path.insert(0,str(ROOT.parent/'trial-marathon/flint046'))
import adapter as a
MATCH=a.D.parent/'match-046'

def charge(o):
    # bridge.gd is_charging is a behavior type, NOT a charge timer.
    if not o.get('is_charging'):return False
    v=o.get('velocity') or {};d=o.get('charge_direction') or {}
    speed=math.hypot(v.get('x',0),v.get('y',0))
    return speed>650 or (speed<45 and math.hypot(d.get('x',0),d.get('y',0))>0)

class Packets:
    def __init__(self):
        self.model,base,_=tx.load_policy(True)
        self.model.jepa,self.shop=loader(base)
        self.dirs=np.array([a.ACTION_VECTORS[i] for i in range(9)],'d')
        self.past=deque(maxlen=24)
        self.wave=0
        self.tracker=a.hf_move.ShotTracker()
        self.planner=ct.CDLL(str(p.DLL))
        self.planner.observe_live.argtypes=[P,I,P,P,P,P]
        self.planner.observe_live.restype=None
        self.planner.set_costs.argtypes=[P];self.planner.set_costs.restype=None
        self.planner.set_costs(np.asarray(p.DEFAULT,'f').ctypes.data_as(P))
        self.planner.pressure.argtypes=[P,P,P];self.planner.pressure.restype=None
        self.planner.choose_live.argtypes=[I,P,P];self.planner.choose_live.restype=I
        self.route=ct.CDLL(str(a.D/'flint.dll'))
        self.route.guide.argtypes=[P,I,P,P,P,P];self.route.guide.restype=None
        self.route.route_live.argtypes=[P,I,P,I,I,P,ct.c_double,P];self.route.route_live.restype=I
        self.style=np.array([6,2.7,-6,8,1.1,.62],'d')
        self.calls=0
    def encode(self,state,prev,stats):
        w=state['wave'];c=state['combat'];p0=state['player'];counters=state['counters']
        x=p0['position']['x'];y=p0['position']['y']
        hp=p0['health'];mx=max(1,p0['max_health'])
        if self.wave!=w['number']:
            self.wave=w['number'];self.past.clear();self.until=0.;self.prior=hp
            prev=0
        t=w['duration']-w['time_left']
        if hp<self.prior:self.until=t+.45
        self.prior=hp
        # Use only previously known build stats and the current packet.
        immunity=p0.get('immunity_remaining')
        if immunity is None:immunity=max(0.,self.until-t)
        reach=max(37,120*(1+stats.get('pickup_range',0)/100))
        f=np.zeros((321,10),'f')
        f[0]=[x,y,state['arena']['width'],state['arena']['height'],hp,mx,c['move_speed'],prev,self.wave,w['duration']]
        count=1
        for kind,key,limit in ((1,'enemies',64),(2,'projectiles',40),(3,'attack_indicators',64),(4,'pickups',32)):
            items=[o for o in state[key] if o.get('position') and not o.get('dead')]
            if kind==2:
                items=[o for o in items if o.get('hostile',True) and o.get('id')!='res://projectiles/explosion.tscn']
                velocity=self.tracker.observe(state,items)
            if kind==3:items=[o for o in items if o.get('slash_frames') or o.get('shape')=='circle']
            if len(items)>limit:items.sort(key=lambda o:(o['position']['x']-x)**2+(o['position']['y']-y)**2)
            for o in items[:limit]:
                pos=o['position'];v=o.get('velocity') or {}
                if kind==2:v=velocity.get(o.get('runtime_id'),v)
                k=kind;radius=o.get('radius') or {1:20,2:17}.get(kind,0)
                r=[o.get('rotation',0),o.get('time_to_activate',0),o.get('duration') or .12,0]
                if kind==1:
                    health=o.get('health',0)
                    r=[o.get('contact_damage',0),health,int(charge(o)),health if o.get('is_boss') or o.get('is_elite') else 0]
                if kind==4:
                    cat=o.get('category')
                    if cat not in ('material','healing','crate'):continue
                    extra=0 if cat=='material' else 1 if cat=='healing' else 3 if 'legendary' in o.get('id','') else 2
                    k+=extra;r=[extra,0,0,0]
                f[count]=[k,pos['x'],pos['y'],v.get('x',0),v.get('y',0),radius,*r]
                count+=1
        row=np.zeros(FULL,'f')
        header=np.array([counters['materials'],t,bool(w.get('is_horde')),np.count_nonzero(f[1:count,9]),0],'f')
        self.planner.observe_live(f.ctypes.data,count,header.ctypes.data,row.ctypes.data,row[1296:].ctypes.data,row[1360:].ctypes.data)
        s=row[1370:];guns=c['weapons']
        velocity=p0.get('velocity') or {}
        if not guns:raise ValueError('expected Ghost Flint loadout')
        d=c['dodge'] # combat is fractional; shop/build and attack speed use percentage points
        assert 0<=d<=1
        s[:17]=[hp/mx,mx,c['armor'],d,stats['lifesteal']/100,immunity,len(guns),
            sum(o['damage'] for o in guns)/len(guns),sum(o['range'] for o in guns)/len(guns),
            min(o['cooldown_seconds'] for o in guns),sum(o['ready'] for o in guns)/len(guns),
            c['attack_speed'],self.wave,counters['roster_count'],reach,velocity.get('x',0),velocity.get('y',0)]
        assert lib.describe_live(f.ctypes.data,count,self.dirs.ctypes.data,row.ctypes.data,row[1296:].ctypes.data,s.ctypes.data)==0
        hist=row[216:1296].reshape(5,216)
        for j,age in enumerate(a.small_net.AGES):hist[j]=self.past[-min(age,len(self.past))] if self.past else row[:216]
        self.past.append(row[:216].copy())
        assert np.isfinite(row).all() and s[17]+s[25]>=s[13]
        return row,f,count
    @torch.no_grad()
    def predict(self,state,prev,stats):
        row,f,count=self.encode(state,prev,stats)
        s=row[1370:]
        cost=inference(self.model,torch.from_numpy(row[None])).numpy()
        base=row[1360:1370]
        self.route.guide(f.ctypes.data,count,self.dirs.ctypes.data,cost.ctypes.data,self.style.ctypes.data,base.ctypes.data)
        params=np.array([3*np.clip((s[0]-.45)/.4,0,1),np.clip(state['combat']['weapon_range']*.70,195,350),.12,0,0],'f')
        report=np.zeros(12,'f')
        self.planner.pressure(cost.ctypes.data,params.ctypes.data,report.ctypes.data)
        probs=torch.from_numpy(base[:9]-cost[0]).softmax(0)
        proposed=int(torch.multinomial(probs,1))
        planned=self.planner.choose_live(proposed,probs.data_ptr(),report.ctypes.data)
        route=np.array((.51,4.8,2.4,1.,2.,.49) if self.wave>=4 else (0.,)*6,'d')
        if self.wave==9:
            q=sw.W9
            route[:]=q['radius'],q['orbit'],q['risk'],q['inertia'],2,q['lookahead']
        telemetry=np.zeros(5,np.uint64)
        def choose(rad):
            return self.route.route_live(f.ctypes.data,count,self.dirs.ctypes.data,planned,proposed,route.ctypes.data,rad,telemetry.ctypes.data)
        action=choose(float(s[14]))
        assert 0<=action<9
        # Evaluate the same pre-collector route when a material detour may add danger.
        if telemetry[3] and s[26+6*action+2]>.06:
            backup=f.copy()
            f[f[:,0]==4,0]=8
            prior=choose(float(s[14]))
            f[:]=backup
            if s[26+6*action+2]>s[26+6*prior+2]+.06:action=prior
        action=lib.revise_live(action,s.ctypes.data)
        self.calls+=1
        return action,row

@torch.no_grad()
def replay():
    assert a.pins()==sw.read(MATCH/'settings.json')['weights']
    torch.manual_seed(276)
    adapter=Packets()
    builds=sw.read(MATCH/'builds.json')
    frames=list(map(json.loads,gzip.open(MATCH/'samples.jsonl.gz')))
    prev=0;results=[]
    for state in frames:
        w=state['wave']['number']
        stats=builds[str(w-1)]['stats'] if w>1 else {'lifesteal':0}
        action,row=adapter.predict(state,prev,stats)
        assert 0<=action<9
        prev=state['applied']
        # Only 1/12 packets were recorded. Never look ahead to fill history.
        adapter.past.extend(adapter.past[-1] for _ in range(11))
        results.append(row)
    s=np.array(results)[:,1370:]
    assert int(s[:,22].sum())==298 and int(s[:,23].sum())==4
    assert s[:,25].max()==28 and s[:,18].max()>0 and s[:,24].max()>0
    assert np.isclose(s[-1,3],.39) and np.isclose(s[-1,4],.02)
    move=NS(safe=False,pickup=120.)
    shop=a.Shop(move);shop.net=adapter.shop
    screens=[json.loads(t) for t in (MATCH/'shop.jsonl').read_bytes().splitlines()]
    logged=[json.loads(t) for t in (MATCH/'flint-shop.jsonl').read_bytes().splitlines()]
    with tempfile.TemporaryDirectory() as temp:
        rolls=0
        for i,(e,v) in enumerate(zip(screens,logged)):
            if not i or (e['wave']['number'],e['phase'])!=(screens[i-1]['wave']['number'],screens[i-1]['phase']):rolls=0
            e['ui']={'actions':e.pop('actions')}
            menu=NS(stats=Counter(v['stats']),hp=v['stats']['max_hp'],_shop_rerolls=rolls,upgrade_rolls=rolls,output=Path(temp),rejected=set())
            move.safe=v['comfortable']
            act=shop.choose(menu,e,None)
            assert act['enabled']
            if v['selected']==4:rolls+=1
        assert shop.steps==len(logged)==68
    report=dict(packets=adapter.calls,shop=shop.steps,fruit_observations=int(s[:,22].sum()),
        crate_observations=int(s[:,23].sum()),max_hidden=int(s[:,25].max()),
        charge_cue_packets=int((s[:,18]>0).sum()),indicator_packets=int((s[:,24]>0).sum()),
        note='Packet replay only. Sampled history, inferred charge and immunity, no game connection.',
        pins=sw.read(OUT/'package.json'),fallback=False)
    save(OUT/'replay.json',report)
    print({k:v for k,v in report.items() if k!='pins'})
if __name__=='__main__':replay()
