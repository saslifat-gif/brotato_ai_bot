"""Shared live observation encoding and Boss Lab sampling."""
import torch


class LivePredictor:
    def stance(self, state, prev, n, cost):
        return 0.

    @torch.inference_mode()
    def predict(self,state,prev):
        p=state['player']
        pos=p.get('position') or {}
        arena=state.get('arena') or {}
        wave=state['wave']
        width,height=arena.get('width') or 2048,arena.get('height') or 1536
        x,y=pos.get('x',width*.5),pos.get('y',height*.5)
        speed=(state.get('combat') or {}).get('move_speed') or 450
        frame=self.frame
        frame[0]=(x,y,width,height,p.get('health') or 0,p.get('max_health') or 1,
                  speed,prev,wave['number'],wave.get('duration') or 60)
        extra=np.zeros((120,5),'f')
        n=1
        for kind,key,limit in ((1,'enemies',120),(2,'projectiles',40),
                               (3,'attack_indicators',64),(4,'pickups',96)):
            items=[a for a in (state.get(key) or ()) if a.get('position') and not a.get('dead')]
            if kind==2:
                items=[a for a in items if a.get('hostile',True) and
                       a.get('id')!='res://projectiles/explosion.tscn']
                self.shot_velocities=self.tracker.observe(state,items)
            elif kind==3:
                items=[a for a in items if a.get('slash_frames') or a.get('shape')=='circle']
            elif kind==4:
                items=[a for a in items if a.get('category')=='material']
            if len(items)>limit:
                items.sort(key=lambda a:(a['position']['x']-x)**2+(a['position']['y']-y)**2)
            for a in items[:limit]:
                q=a['position']
                v=a.get('velocity') or {}
                if kind==2:
                    v=self.shot_velocities.get(a.get('runtime_id'),v)
                r=a.get('radius') or (17 if kind==2 else 20 if kind==1 else 0)
                if kind==1:
                    d=a.get('charge_direction') or {}
                    pursuit=a.get('id')=='pursuer'
                    locked=bool(a.get('is_charging') and (d.get('x') or d.get('y')))
                    # The bridge supplies direction but not the remaining wind-up.
                    # Treat the locked dash as imminent.
                    extra[n-1]=(2 if pursuit else 1 if locked else 0,d.get('x',0),d.get('y',0),int(locked),a.get('health') or 1)
                    self.charges+=int(locked)
                frame[n]=(kind,q['x'],q['y'],v.get('x') or 0,v.get('y') or 0,r,
                          (a.get('contact_damage') or 7) if kind==1 else (a.get('rotation') or 0),
                          a.get('time_to_activate') or 0,a.get('duration') or .12, (a.get("health") or 1) if kind==1 and (a.get("is_boss") or a.get("is_elite")) else 0)
                n+=1
        if self.wave!=wave['number']:
            self.past.clear()
            self.wave=wave['number']
            self.still=0
            self.cfg=lucky_config.settings(int(self.wave))
            self.lib.config(int(self.cfg['mpc']),0)
        combat=state.get('combat') or {}
        if combat.get('character_id') not in (None,'character_lucky'):raise ValueError('Unexpected active character')
        reach=combat.get('weapon_range') or 400
        c=np.array([state['counters']['materials'],frame[0,9]-wave['time_left'],bool(wave.get('is_horde')),np.count_nonzero(frame[1:n,9]),self.still],'f')
        x=np.zeros((1,216),'f')
        near=np.zeros((1,64),'f')
        base=np.zeros((1,10),'f')
        c=np.concatenate((c,extra.ravel()))
        self.chase_calls+=int(self.wave>=11 and (extra[:,0]==2).any())
        self.lib.observe_live(frame,n,c,x,near,base)
        if base[0,9]!=0:raise RuntimeError("Unexpected income stance")
        self.stance_bonus=float(base[0,9])
        x,near,base=map(torch.from_numpy,(x,near,base))
        h=torch.stack([self.past[-min(age,len(self.past))] for age in small_net.AGES],1) if self.past else x[:,None].expand(-1,5,-1)
        self.past.append(x)
        short=12*self.model(x,h).sigmoid()
        draft=live_refiner.proposal(base,short)
        z=self.jepa.predict(x,h,near)
        _,risk=self.refiner(z,draft,x,near,self.jepa.readout)
        cost=short+8*(risk-risk[:,:1])
        params=np.array([12.0*np.clip((frame[0,4]/frame[0,5]-.45)/.4,0,1),160,.12,0,4],'f')
        report=np.zeros(6,'f')
        if self.cfg['guard_mode']=='all':
            self.lib.pressure(cost.numpy(),params,report)
        food=np.array([(a['position']['x'],a['position']['y']) for a in state.get('pickups',[]) if a.get('position') and a.get('category') in ('fruit','food','healing')],'f')
        self.lib.route_bias(cost.data_ptr(),*frame[0,:4],speed,*frame[0,4:6],self.wave,food.ctypes.data,len(food),self.cfg['route_gain'])
        probs=live_refiner.proposal(base,cost)[0].softmax(0)
        a=int(torch.multinomial(probs,1))
        b=self.lib.choose_live(a,probs.numpy(),self.diag)
        self.steps+=1
        if self.output and (self.steps%24==1 or a!=b):
            with (self.output/'mpc-live.jsonl').open('a') as f:
                print(json.dumps(dict(wave=self.wave,calls=self.steps,chase_frames=self.chase_calls,charges=self.charges,approach=self.cfg["guard_mode"],stance=self.stance_bonus,proposed=a,planned=b,searches=int(self.diag[1]),changes=int(self.diag[2]))),file=f)
        return b,None,probs[b].log()

import sys,ctypes as ct,json,numpy as np
from collections import deque
from pathlib import Path

from v4.streamer_projectiles import ShotTracker
D=Path(__file__).resolve().parents[2]/'mpc-trial/tools/boss_lab/transformer_mpc'
sys.path[:0]=[str(D),str(D/'jepa')]
import small_net,world,live_refiner
ROOT=Path(__file__).resolve().parents[2]
HF=ROOT/'offline-lucky-transformer-v2/pursuer-candidate'
sys.path.insert(0,str(HF))
import lucky_config,windows_adapter,lucky_policy,hashlib

class Movement(LivePredictor):
    def __init__(self,output=None):
        torch.set_num_threads(1)
        self.output=output
        self.wave=None
        self.steps=0
        self.tracker=ShotTracker()
        self.frame=np.empty((321,10),'f')
        self.diag=np.zeros(12,'f')
        self.past=deque(maxlen=24)
        self.model=small_net.load()
        self.jepa=world.restore()
        for model,name in ((self.model,'temporal.pt'),(self.jepa,'jepa.pt')):
            model.load_state_dict(torch.load(HF/name,map_location='cpu',weights_only=True),strict=True)
        self.refiner=live_refiner.restore()
        for m in (self.model,self.jepa,self.refiner):m.eval().requires_grad_(False)
        self.lib=ct.CDLL(str(ROOT/'lucky_live.dll'))
        self.lib.tune_chase.argtypes=[ct.c_float]
        self.lib.tune_chase.restype=None
        self.lib.tune_chase(lucky_config.CONFIG['tune_chase'])
        self.chase_calls=self.charges=0
        self.lib.route_bias.restype=None
        self.lib.route_bias.argtypes=[ct.c_void_p]+[ct.c_float]*7+[ct.c_int,ct.c_void_p,ct.c_int,ct.c_float]
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        self.lib.observe_live.argtypes=[f,ct.c_int,f,f,f,f]
        self.lib.pressure.argtypes=[f,f,f]
        self.lib.observe_live.restype=self.lib.pressure.restype=None
        self.lib.choose_live.argtypes=[ct.c_int,f,f]


def pins():
    cfg=lucky_config.CONFIG
    assert tuple(cfg['history'])==tuple(small_net.AGES)
    files=[HF/f for f in list(cfg['weights'])+['manifest.json','chase.c','chase.dll','windows_adapter.py','lucky_policy.py','lucky_config.py','stick_survival.py']]
    files+=[ROOT/'lucky_live.dll',ROOT/'lucky_live.c',D/'jepa/small_net.py',D/'jepa/world.py',D/'live_refiner.py']
    out={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert all(out[k]==v for k,v in cfg['weights'].items())
    assert out['chase.dll']==cfg['route_dll_sha256']
    assert out['refiner.pt']==hashlib.sha256((D/'refine/refiner.pt').read_bytes()).hexdigest()
    return out

class Shop(windows_adapter.Shop):
    def choose(self,menu,state,saved):
        original=lucky_policy.decide
        audit={}
        def record(net,view):
            idx,logits=original(net,view)
            audit.update(selected=idx,logits=logits,legal=list(range(len(logits))),
                         button=view[-1][idx]['id'],wave=state['wave']['number'])
            return idx,logits
        lucky_policy.decide=record
        try:
            decision=super().choose(menu,state,saved)
        finally:
            lucky_policy.decide=original
        if decision is not None:
            with (menu.output/'lucky-shop.jsonl').open('a') as log:
                print(json.dumps(audit),file=log)
        return decision
