"""One frozen real Sick rush trial; not a series or promotion."""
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
from ledger import RollLedger
import rules, upgrade
from power import power_buy
from collections import deque
import time
D=Path(__file__).resolve().parent
R=D.parents[1]/'rust-arena'
S=R/'flint_items/sensors'
P,I=ct.c_void_p,ct.c_int
RUN=R/'runs/sick-merge10-93210001'
PAIR=R/'runs/sick-merge-compare-93110001'
POLICY=R/'target/policy8841/policy.dll'
SMG='weapon_smg'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def final():
    a=read(RUN/'training.json')[4]
    assert a['batch']==5 and read(R/'runs/sick-merge-validation-93310001/selected.json')['selected']['hash']==a['hash']
    dev=R/'runs/sick-force-95410001'
    assert read(dev/'manifest.json')['parent']==a['hash'] and read(dev/'summary.json')['both']['n']==32
    f=S/'sickforce/force.py'
    assert sha(f)==read(dev/'manifest.json')['source']
    src=f.read_text(encoding='utf-8')
    assert (D/'power.py').read_text()==src[src.index('def power_buy'):src.index('class Engine')]
    ck=RUN/a['checkpoint']
    assert a['steps']==8875357 and a['updates']==2176 and not a['mpc'] and not a['fallback']
    assert a==read(ck/'checkpoint.json') and sha(ck/'joint.pt')==a['hash']=='9e8baa59b234ef0d781faa4a8ac2db414377852f77a1b5e39aba5da6162022fb'
    meta=read(RUN/'manifest.json')
    assert meta['parent']==read(PAIR/'manifest.json')['parent'] and read(PAIR/'summary.json')['merge']['n']==64 and meta['collector']=='rush'
    assert all(sha(R.parent/k)==v for k,v in meta['pins'].items())
    assert sha(D/'rules.py')==sha(S/'sick11/sustainable.py') and sha(D/'upgrade.py')==sha(S/'sickmerge/upgrade.py')
    for name in ('ledger.py',):
        assert sha(D/name)==read(D.parent/'sick048/pins.json')[name]
    return ck
def pins():
    ck=final()
    paths=[ck/'joint.pt',ck/'checkpoint.json',RUN/'training.json',PAIR/'manifest.json',PAIR/'summary.json',POLICY,
      S/'sickrush/rush.cpp',S/'sick11/sick.cpp',S/'sick/turn.cpp',Path(hf_move.world.__file__),
      Path(small_net.__file__),Path(live_refiner.__file__),Path(wr.__file__),
      Path(hf_move.__file__),D.parent/'v4/streamer_projectiles.py',
      *[D/k for k in ('adapter.py','power.py','upgrade.py','launch.py','rules.py','ledger.py','run.py','live.cpp','live.dll','audit.py','once.py')]]
    return {p.name:sha(p) for p in paths}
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
        self.parts={'temporal':small_net.Temporal(),'jepa':hf_move.world.World(),
                    'refiner':live_refiner.Refiner(),'shop':wr.ShopTransformer()}
        assert set(weights)==set(self.parts)
        self.hooks=Counter()
        self.counts={}
        for key,part in self.parts.items():
            part.load_state_dict(weights[key],strict=True)
            part.eval().requires_grad_(False)
            assert all(torch.equal(v,weights[key][k]) for k,v in part.state_dict().items())
            self.counts[key]=sum(v.numel() for v in part.parameters())
        assert self.counts==read(RUN/'manifest.json')['params']
        for name,module in [('movement',self.parts['temporal']),('forecast',self.parts['jepa'].predictor),
                          ('refiner',self.parts['refiner']),('shop',self.parts['shop'])]:
            module.register_forward_hook(lambda *args,k=name:self.hooks.update([k]))
        self.stats=Counter(lifesteal=25,armor=0,hp_regeneration=-100)
        self.telemetry=np.zeros(4,np.int32)
        self.steps=0
        self.times=[]
        self.adjusted=0
        print('Frozen joint',ck.name,self.sha,self.counts,'| MPC disabled',flush=True)
        self.dirs=np.array([ACTION_VECTORS[i] for i in range(9)],'d')
        self.past=deque(maxlen=24)
        self.wave=0
        self.tracker=hf_move.ShotTracker()
        self.policy=ct.CDLL(str(POLICY))
        self.policy.observe_live.argtypes=[P,I,P,P,P,P]
        self.policy.observe_live.restype=None
        assert not hasattr(self.policy,'set_costs')
        self.policy.policy_calls.restype=ct.c_longlong
        self.start_calls=self.policy.policy_calls()
        self.policy.pressure.argtypes=[P,P,P];self.policy.pressure.restype=None
        self.policy.choose_live.argtypes=[I,P,P];self.policy.choose_live.restype=I
        self.route=ct.CDLL(str(D/'live.dll'))
        assert self.route.rush_tests()==self.route.dodge_test()==0
        self.route.apply_live.argtypes=[P,I,P,I,P,P,P,P,P]
        self.route.apply_live.restype=I
    def summary(self):
        h=self.hooks
        assert h['movement']==h['forecast']==h['refiner']==self.steps==self.policy.policy_calls()-self.start_calls
        return dict(checkpoint=self.sha,actual_calls=dict(h),mpc_calls=0,params=self.counts,
                    collector_fields=['targets','crowded','changed_top_score','projected_contact'],
                    latency_ms=np.percentile(self.times,[50,95,99]).tolist())
    @torch.inference_mode()
    def predict(self,state,prev):
        started=time.perf_counter()
        w=state['wave'];c=state['combat'];p0=state['player'];counters=state['counters']
        assert c['character_id']=='character_sick'
        if self.wave!=w['number']:
            self.wave=w['number'];self.past.clear();prev=0
        x=p0['position']['x'];y=p0['position']['y']
        hp=p0['health'];mx=max(1,p0['max_health'])
        guns=c['weapons']
        assert guns and all(g['id']==SMG or g['id'].startswith(SMG+'_') for g in guns)
        speed=c.get('move_speed') or 450
        if c.get('move_speed_source')=='uncalibrated_base_speed':speed=max(140,math.floor(450+4.5*self.stats['speed']))
        f=np.zeros((321,10),'f')
        f[0]=[x,y,state['arena']['width'],state['arena']['height'],hp,mx,speed,prev,self.wave,w['duration']]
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
        # Raw training observations use enemies, hostile projectiles and generic pickups.
        # The separate risk/collection overlay also receives charge cues and indicators.
        raw=np.ascontiguousarray(f[:count][(np.arange(count)==0)|(f[:count,0]!=3)])
        raw[0]=f[0]
        en=np.flatnonzero(raw[:,0]==1);en=en[en>0]
        raw[en,7]=0;raw[en,8]=.12
        loot=np.flatnonzero(raw[:,0]>=4);loot=loot[loot>0]
        raw[loot,0]=4;raw[loot,5]=16;raw[loot,6]=0;raw[loot,8]=.12
        row=np.zeros(1370,'f')
        header=np.array([counters['materials'],w['duration']-w['time_left'],bool(w.get('is_horde')),np.count_nonzero(f[1:count,9]),0],'f')
        self.policy.observe_live(raw.ctypes.data,len(raw),header.ctypes.data,row.ctypes.data,row[1296:].ctypes.data,row[1360:].ctypes.data)
        hist=row[216:1296].reshape(5,216)
        for j,age in enumerate(small_net.AGES):hist[j]=self.past[-min(age,len(self.past))] if self.past else row[:216]
        self.past.append(row[:216].copy())
        assert np.isfinite(row).all() and row[-1]==0
        z=torch.from_numpy(row[None]);base=z[:,1360:]
        cur=z[:,:216];h=z[:,216:1296].view(1,5,216);near=z[:,1296:1360]
        short=12*self.parts['temporal'](cur,h).sigmoid()
        world=self.parts['jepa']
        draft=live_refiner.proposal(base,short)
        _,risk=self.parts['refiner'](world.predict(cur,h,near),draft,cur,near,world.readout)
        cost=(short+8*(risk-risk[:,:1]))[0].contiguous().numpy()
        reach=c.get('weapon_range') or 400
        stats=np.array([max(0,150*(1+self.stats['pickup_range']/100)),c['armor'],
            self.stats.get('lifesteal',25)/100,len(guns),reach],'d')
        assert self.route.apply_live(raw.ctypes.data,len(raw),f.ctypes.data,count,self.dirs.ctypes.data,cost.ctypes.data,
            base.data_ptr(),stats.ctypes.data,self.telemetry.ctypes.data)==0
        params=np.array([3*np.clip((hp/mx-.45)/.4,0,1),np.clip(reach*.70,195,350),.12,0,0],'f')
        report=np.zeros(12,'f')
        self.policy.pressure(cost.ctypes.data,params.ctypes.data,report.ctypes.data)
        probs=(base[0,:9]-torch.from_numpy(cost)).softmax(0)
        proposed=int(torch.multinomial(probs,1))
        action=self.policy.choose_live(proposed,probs.data_ptr(),report.ctypes.data)
        assert proposed==action and 0<=action<9
        self.steps+=1;self.times.append(1000*(time.perf_counter()-started))
        return action,None,probs[action].log()

class Shop:
    def __init__(self,move):
        self.move=move;self.ledger=RollLedger();self.steps=0
        self.net=move.parts['shop']

    @torch.inference_mode()
    def choose(self,menu,state,saved):
        phase=state['phase'];shop=phase=='shop';up=phase=='upgrade'
        w=int(state['wave']['number']);build=state['build']
        if build['character_id']!='character_sick':raise ValueError('character')
        held=build['weapons']
        if not held or any(g['id'] not in [SMG+'_'+str(i) for i in range(1,5)] for g in held):
            raise ValueError('Only SMGs permitted')
        guns=tuple(int(g['id'][-1]) for g in held)
        stats=Counter(menu.stats)
        for k,v in build.get('stats',{}).items():
            if isinstance(v,(int,float)) and k.startswith('stat_'):stats[k[5:]]=v
        cash=int(state['counters']['materials'])
        items=Counter(c['id'] for c in build.get('items',[]))
        extras=Counter()
        for c in build.get('items',[]):
            for e in c.get('effects',[]):
                if e.get('key') in ('pickup_range','enemy_health','piercing') and isinstance(e.get('value'),(int,float)) and not e.get('custom_key'):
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
            if weapon and (k!=SMG+'_'+str(tier+1) or (len(guns)>=6 and (tier>=3 or tier+1 not in guns))):continue
            d=Counter()
            for e in c.get('effects',[]):
                if not e.get('custom_key') and not e.get('stat_scaled') and isinstance(e.get('value'),(int,float)):
                    d[e.get('key','').removeprefix('stat_')]+=e['value']
            i=len(cards);acts[i]=a
            cards[i]=dict(id=k,kind='weapon' if weapon else 'upgrade' if up else 'item',
                weapon=SMG if weapon else '',tier=tier,delta=d,price=c.get('price') or 0,base=c.get('value') or 25)
        rolls=available_actions(state,'reroll')
        if shop and rolls and roll<12 and (paid<8 or free>0) and fee<=cash:acts[4]=rolls[0]
        end=available_actions(state,'next_wave' if shop else 'recycle_item') if not up else []
        if end:acts[5]=end[0]
        if not acts:return None
        hp=max(1,stats.get('max_hp',menu.hp or 1))
        b=NS(stats=stats,hp=hp,cash=cash,weapons=[(SMG,i-1) for i in guns],effective=lambda:stats,items=items)
        view=NS(build=b,phase=phase,wave=w,cards=cards,paid=paid,fee=fee,cost=lambda c:c['price'],
            mask=lambda:[j in acts for j in range(6)])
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
            feats[j][start+1:start+4]=[delta['lose_hp_per_second'],delta['structures'] or delta['explosion_size']/25,0]
        x=torch.zeros((1,6,100));mask=torch.ones((1,6),dtype=torch.bool)
        x[0,:len(ids)]=torch.tensor(feats);mask[0,:len(ids)]=False
        logits=self.net(x,mask)[0,:len(ids)].tolist()
        assert all(math.isfinite(q) for q in logits)
        if up and rolls and paid<4 and fee<=cash:
            acts[4]=rolls[0];ids.append(4);logits.append(0.)
        # Only enabled direct purchases or automatic promotions; no inventory UI.
        order=upgrade.plan([g-1 for g in guns],cash,[(i,c['tier'],c['price']) for i,c in cards.items() if c['weapon']],stats) if shop else None
        assert not order or order.merge==-1
        pick=power_buy(view,ids,logits,order,'merge',rules)
        self.steps+=1
        selected=acts[pick]
        with (menu.output/'sick-shop.jsonl').open('a') as stream:
            print(json.dumps(dict(wave=w,phase=phase,selected=pick,legal=ids,button=selected['id'],
              choice=(selected.get('choice') or {}).get('id'),cash=cash,tiers=guns,stats=dict(stats),logits=logits)),file=stream)
        return label(selected,'sick_smg_shop',logits[ids.index(pick)])
