"""One frozen real Ghost Flint trial; not a series or promotion."""
from v4 import hf_move,wr_v2
from v4.hf_move import np,torch,ct,small_net,live_refiner
from brotato_ai.domain.actions import ACTION_VECTORS
from v4.ui_automation import available_actions
from v4.rounded_menu import label
from types import SimpleNamespace as NS
from collections import Counter
from pathlib import Path
import hashlib,json,math
import wr_policy as wr
from rules import rank,RollLedger,premium,FLINT

D=Path(__file__).resolve().parent
R=D.parents[1]/'rust-arena'
import sys,time
from collections import deque
sys.path.insert(0,str(R/'flint_items/sensors/strike'))
import motion_model as mm
v=mm.base
lib=mm.api
P,I=ct.c_void_p,ct.c_int
FULL=1450
RUN=R/'runs/flint-strike1-resume-90610001'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def final():
    history=read(RUN/'training.json')
    a=history[-1]
    assert a['steps']>=1000000 and history[-2]['steps']<1000000
    assert sum(b['metrics']['policy_calls'] for b in history)==a['steps']
    assert all(not b['mpc'] and not b['fallback'] and not b['metrics']['mpc_calls'] for b in history)
    ck=RUN/a['checkpoint']
    assert a==read(ck/'checkpoint.json') and sha(ck/'joint.pt')==a['hash']
    assert read(R/'runs/flint-strike-check-90210001/paired.json')['hash']==a['hash']
    return ck
def pins():
    ck=final()
    paths=[ck/'joint.pt',ck/'checkpoint.json',RUN/'training.json',mm.DLL,v.POLICY,
       mm.D/'motion_model.py',mm.BASE/'volume_model.py',mm.BASE.parent/'features.py',
       Path(v.tx.__file__),Path(small_net.__file__),Path(live_refiner.__file__),Path(wr.__file__),
       Path(hf_move.__file__),D.parent/'v4/streamer_projectiles.py',
       *[D/k for k in ('adapter.py','rules.py','run.py','live.cpp','flint.dll','audit.py','once.py')]]
    out={p.name:sha(p) for p in paths}
    assert out['policy.dll']==read(RUN/'manifest.json')['sources']['policy.dll']
    assert out['strike.dll']==read(RUN/'manifest.json')['motion']
    return out
def charge(o):
    # bridge.gd is_charging is a behavior type, NOT a charge timer.
    if not o.get('is_charging'):return False
    v=o.get('velocity') or {};d=o.get('charge_direction') or {}
    speed=math.hypot(v.get('x',0),v.get('y',0))
    return speed>650 or (speed<45 and math.hypot(d.get('x',0),d.get('y',0))>0)

class Movement:
    def __init__(self,output=None):
        torch.set_num_threads(1)
        self.output=output
        ck=final()
        self.sha=sha(ck/'joint.pt')
        weights=torch.load(ck/'joint.pt',map_location='cpu',weights_only=True)
        # Construct only uninitialized components, then load one complete joint state.
        parts=NS(model=small_net.Temporal(),refiner=live_refiner.Refiner())
        self.net=v.Joint(parts,v.Forecast(),v.Shop(wr.ShopTransformer(),torch.ones(100)),(torch.zeros(144),torch.ones(144)))
        self.net.load_state_dict(weights,strict=True)
        self.net.eval().requires_grad_(False)
        self.net.forecast._fresh=self.net.forecast.versions()
        assert all(torch.equal(z,weights[k]) for k,z in self.net.state_dict().items())
        self.counts=self.net.counts()
        self.hooks=Counter()
        for k,m in [('movement',self.net.movement),('forecast',self.net.forecast.encoder),
                    ('refiner',self.net.refiner),('shop',self.net.shop),('shared',self.net.shared)]:
            m.register_forward_hook(lambda *args,key=k:self.hooks.update([key]))
        self.stats=Counter()
        self.safe=False
        self.telemetry=np.zeros(5,np.uint64)
        self.steps=0
        self.times=[]
        self.adjusted=0
        print('Frozen joint',ck.name,self.sha,self.counts,'| MPC disabled',flush=True)
        self.dirs=np.array([ACTION_VECTORS[i] for i in range(9)],'d')
        self.past=deque(maxlen=24)
        self.wave=0
        self.tracker=hf_move.ShotTracker()
        self.policy=ct.CDLL(str(v.POLICY))
        self.policy.observe_live.argtypes=[P,I,P,P,P,P]
        self.policy.observe_live.restype=None
        assert not hasattr(self.policy,'set_costs')
        self.policy.policy_calls.restype=ct.c_longlong
        self.start_calls=self.policy.policy_calls()
        self.policy.pressure.argtypes=[P,P,P];self.policy.pressure.restype=None
        self.policy.choose_live.argtypes=[I,P,P];self.policy.choose_live.restype=I
        self.route=ct.CDLL(str(D/'flint.dll'))
        self.route.guide.argtypes=[P,I,P,P,P,P];self.route.guide.restype=None
        self.route.route_live.argtypes=[P,I,P,I,I,P,ct.c_double,P];self.route.route_live.restype=I
        self.style=np.array([6,2.7,-6,8,1.1,.62],'d')

    def summary(self):
        h=self.hooks
        assert h['movement']==h['forecast']==h['refiner']==self.steps==self.policy.policy_calls()-self.start_calls
        assert h['shared']==self.steps+h['shop']
        return dict(checkpoint=self.sha,actual_calls=dict(h),mpc_calls=0,params=self.counts,
                    sensor_adjustments=self.adjusted,latency_ms=np.percentile(self.times,[50,95,99]).tolist())
    def history(self):
        c=self.last
        q=dict(hp=self.prior,maxhp=self.mx,damage=self.damage,kills=c['kills'],
               income=max(0,c['materials']-self.cash),materials=max(0,c['materials']-self.cash),
               boxes=self.found[6]+self.found[7],fruits=self.found[5],ticks=len(self.hp),
               spawned=c['kills']+c['roster_count'])
        # End-of-wave estimates based solely on observed combat packets.
        h=v.history(q,np.asarray(self.hp),self.start_hp)
        return torch.from_numpy(np.r_[self.total/len(self.hp),np.arcsinh(h/v.SCALES)].astype('f')[None])
    def encode(self,state,prev,stats):
        w=state['wave'];c=state['combat'];p0=state['player'];counters=state['counters']
        x=p0['position']['x'];y=p0['position']['y']
        hp=p0['health'];mx=max(1,p0['max_health'])
        if self.wave!=w['number']:
            self.wave=w['number'];self.past.clear();self.until=0.;self.prior=hp
            prev=0
            self.total=np.zeros(144,'d');self.hp=[];self.start_hp=hp
            self.found=Counter();self.seen=Counter()
            self.cash=counters['materials'];self.damage=0
        self.damage+=max(0,self.prior-hp)
        self.mx=mx;self.last=counters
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
            items=[o for o in (state.get(key) or []) if o.get('position') and not o.get('dead')]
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
        self.policy.observe_live(f.ctypes.data,count,header.ctypes.data,row.ctypes.data,row[1296:].ctypes.data,row[1360:].ctypes.data)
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
        for j,age in enumerate(small_net.AGES):hist[j]=self.past[-min(age,len(self.past))] if self.past else row[:216]
        self.past.append(row[:216].copy())
        assert np.isfinite(row).all() and s[17]+s[25]>=s[13]
        return row,f,count
    @torch.inference_mode()
    def predict(self,state,prev):
        t0=time.perf_counter()
        row,f,count=self.encode(state,prev,self.stats)
        s=row[1370:]
        self.total+=np.r_[row[1296:1360],s];self.hp.append(float(s[0]))
        seen=Counter(int(t) for t in f[1:count,0] if t>=5)
        self.found.update(self.seen-seen);self.seen=seen
        self.safe=bool(s[0]>=.75 and self.damage<=.45*self.mx and self.last['kills']>=4*self.last['roster_count'])
        cost=self.net.combat(torch.from_numpy(row[None]))[0].contiguous().numpy()
        base=row[1360:1370]
        self.route.guide(f.ctypes.data,count,self.dirs.ctypes.data,cost.ctypes.data,self.style.ctypes.data,base.ctypes.data)
        params=np.array([3*np.clip((s[0]-.45)/.4,0,1),np.clip(state['combat']['weapon_range']*.70,195,350),.12,0,0],'f')
        report=np.zeros(12,'f')
        self.policy.pressure(cost.ctypes.data,params.ctypes.data,report.ctypes.data)
        probs=torch.from_numpy(base[:9]-cost[0]).softmax(0)
        proposed=int(torch.multinomial(probs,1))
        planned=self.policy.choose_live(proposed,probs.data_ptr(),report.ctypes.data)
        assert proposed==planned
        route=np.zeros(6,'d')
        action=self.route.route_live(f.ctypes.data,count,self.dirs.ctypes.data,planned,proposed,route.ctypes.data,float(s[14]),self.telemetry.ctypes.data)
        assert 0<=action<9
        if s[26+6*action+2]>s[26+6*planned+2]+.06:action=planned
        action=lib.revise_live(action,s.ctypes.data)
        assert 0<=action<9
        self.adjusted+=int(action!=planned)
        self.steps+=1
        self.times.append(1000*(time.perf_counter()-t0))
        return action,None,probs[action].log()

class Shop:
    def __init__(self,move):
        self.move=move;self.ledger=RollLedger();self.steps=0
        self.net=move.net

    @torch.inference_mode()
    def choose(self,menu,state,saved):
        phase=state['phase'];shop=phase=='shop';up=phase=='upgrade'
        w=int(state['wave']['number']);build=state['build']
        if build['character_id']!='character_loud':raise ValueError('character')
        held=build['weapons']
        if not held or any(g['id'] not in [FLINT+'_'+str(i) for i in range(1,5)] for g in held):
            raise ValueError('Only Ghost Flints permitted')
        guns=tuple(int(g['id'][-1]) for g in held)
        stats=Counter(menu.stats)
        for k,v in build.get('stats',{}).items():
            if isinstance(v,(int,float)) and k.startswith('stat_'):stats[k[5:]]=v
        cash=int(state['counters']['materials'])
        items=Counter(c['id'] for c in build.get('items',[]))
        extras=Counter()
        for c in build.get('items',[]):
            for e in c.get('effects',[]):
                if e.get('key') in ('pickup_range','enemy_health') and isinstance(e.get('value'),(int,float)) and not e.get('custom_key'):
                    extras[e['key']]+=e['value']
        stats.update({k:v-stats[k] for k,v in extras.items()})
        self.move.stats=stats.copy()
        roll=menu._shop_rerolls if shop else menu.upgrade_rolls if up else 0
        paid,free,_=self.ledger.observe(state,roll,saved) if shop else (roll,0,'other')
        fee=wr.reroll_fee(w,paid,free,stats['reroll_price_reduction'])
        acts={};cards={};net_acts=[]
        role='buy' if shop else 'upgrade_choice' if up else 'take_item'
        for a in available_actions(state,role):
            c=a.get('choice')
            if not c or len(cards)>=4:continue
            k=c['id'];tier=int(c.get('tier',0))
            if shop:
                if a['name']!='BuyButton' or not c.get('affordable') or not 0<=c.get('price',-1)<=cash:continue
                if (a['id'],k,cash) in menu.rejected:continue
            weapon=k.startswith('weapon_')
            if weapon and (k!=FLINT+'_'+str(tier+1) or (len(guns)>=6 and (tier>=3 or tier+1 not in guns))):continue
            d=Counter()
            for e in c.get('effects',[]):
                if not e.get('custom_key') and not e.get('stat_scaled') and isinstance(e.get('value'),(int,float)):
                    d[e.get('key','').removeprefix('stat_')]+=e['value']
            i=len(cards);acts[i]=a
            cards[i]=dict(id=k,kind='weapon' if weapon else 'upgrade' if up else 'item',
                weapon=FLINT if weapon else '',tier=tier,delta=d,price=c.get('price',0))
        rolls=available_actions(state,'reroll')
        if shop and rolls and roll<12 and (paid<8 or free>0) and fee<=cash:acts[4]=rolls[0]
        end=available_actions(state,'next_wave' if shop else 'recycle_item') if not up else []
        if end:acts[5]=end[0]
        if not acts:return None
        raw=[(6,9,12,20)[tier-1]+stats['melee_damage'] for tier in guns]
        hits=[dict(raw=v,damage=max(1,math.floor(.5+v*(100+stats['percent_damage'])/100))) for v in raw]
        hp=max(1,stats.get('max_hp',menu.hp or 1))
        b=NS(stats=stats,hp=hp,cash=cash,weapons=[(FLINT,i-1) for i in guns],effective=lambda:stats,
             items=items,flint_policy='guide',trial_calls=0,revised=True,comfort=self.move.safe,guns=lambda:hits,audit=Counter())
        view=NS(build=b,phase=phase,wave=w,cards=cards,paid=paid,fee=fee,
                cost=lambda c:c['price'] if 'price' in c else max(1,((10+w)*c['base']+10*w)*max(10,100+stats['items_price'])//1000))
        ids=list(acts)
        for i in ids:
            if i>=4:
                net_acts.append(dict(role='reroll' if i==4 else 'next_wave'));continue
            c=cards[i]
            # Same tier feature slot as in training. No native ID is changed.
            key='weapon_smg_'+str(c['tier']+1) if c['weapon'] else c['id']
            effects=[dict(key=k if k in wr.SIDE else 'stat_'+k,value=v) for k,v in c['delta'].items()]
            net_acts.append(dict(role='upgrade_choice' if not shop else 'buy',choice=dict(id=key,effects=effects,price=c['price'])))
        feats=wr.encode(wr.Build(w,guns,stats,items,hp),cash,paid,fee,not shop,net_acts)
        start=len(wr.KEYS)+10+len(wr.DELTA)+4+6
        for j,i in enumerate(ids):
            if i>=4:continue
            c=cards[i];delta=c['delta']
            feats[j][start:start+4]=[delta['lose_hp_per_second'],premium(view,c)/150 if c['kind']=='item' else 0,
                   delta['consumable_heal']+delta['heal_when_pickup_gold']/8,0]
        x=torch.zeros((1,6,100));mask=torch.ones((1,6),dtype=torch.bool)
        x[0,:len(ids)]=torch.tensor(feats);mask[0,:len(ids)]=False
        logits=self.net.offer(x,mask,self.move.history())[0,:len(ids)].tolist()
        if not all(math.isfinite(x) for x in logits):raise ValueError('non-finite score')
        if up and rolls and paid<4 and fee<=cash:
            acts[4]=rolls[0];ids.append(4);logits.append(0.)
        if len(ids)==1:pick=ids[0]
        else:pick=rank(view,ids,logits,'loud')
        self.steps+=1
        selected=acts[pick]
        with (menu.output/'flint-shop.jsonl').open('a') as stream:
            print(json.dumps(dict(wave=w,phase=phase,selected=pick,legal=ids,button=selected['id'],
              choice=(selected.get('choice') or {}).get('id'),cash=cash,tiers=guns,stats=dict(stats),
              comfortable=b.comfort,audit=dict(b.audit),logits=logits)),file=stream)
        return label(selected,'loud_flint_shop',logits[ids.index(pick)])
