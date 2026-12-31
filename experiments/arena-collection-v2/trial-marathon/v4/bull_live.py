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
                frame[n]=(kind,q['x'],q['y'],v.get('x') or 0,v.get('y') or 0,r,
                          (a.get('contact_damage') or 7) if kind==1 else (a.get('rotation') or 0),
                          (a.get('time_to_activate') or 0) if kind!=1 else {'predator':1,'invoker':2}.get(a.get('id'),0),
                          a.get('duration') or .12, (a.get('health') or a.get('max_health') or 1)*(1 if a.get("is_boss") or a.get("is_elite") or a.get("boss_roster") else -1) if kind==1 else 0)
                n+=1
        if self.wave!=wave['number']:
            self.past.clear()
            self.wave=wave['number']
            self.hp=p['health']
            self.immunity_end=0
        combat=state.get('combat') or {}
        if combat.get('character_id') not in (None,'','character_bull') or combat.get('weapons'):raise ValueError('Expected unarmed Bull')
        now=state.get('published_at_ms',0)
        if p['health']<self.hp:self.immunity_end=now+10000/24
        self.hp=p['health']
        immune=max(0,round((self.immunity_end-now)*.024))
        st=self.stats
        armor=combat.get('armor',st.get('armor',10))
        blast=shop_hit(st,st.get('generators',0))
        regen=st.get('hp_regeneration',15)
        radius=max(1,220*(1+st.get('explosion_size',0)/100))
        c=np.array([state['counters']['materials'],frame[0,9]-wave['time_left'],bool(wave.get('is_horde')),armor,blast,
                    (regen+1.25)/11.25 if regen>0 else 0,radius,immune],'f')
        bull=np.zeros((1,48),'f')
        x=np.zeros((1,216),'f')
        near=np.zeros((1,64),'f')
        base=np.zeros((1,10),'f')
        self.lib.observe_live(frame,n,c,x,near,base,bull)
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
        params=np.array([12*np.clip((frame[0,4]/frame[0,5]-.45)/.4,0,1),160,.12,0,4],'f')
        report=np.zeros(6,'f')
        self.lib.pressure(cost.numpy(),params,report)
        probs=live_refiner.proposal(base,cost)[0].softmax(0)
        a=int(torch.multinomial(probs,1))
        forecast=self.zero
        if self.wave>=11:
            forecast=self.attack(z,x,near,torch.from_numpy(bull)).contiguous().numpy()
            if not np.isfinite(forecast).all():raise ValueError("Invalid attack forecast")
            self.attack_calls+=1
        b=self.lib.choose_live(a,probs.numpy(),self.diag,forecast)
        self.approaches+=int(b!=a and self.wave<=10)
        self.trades+=int(self.diag[12]>0)
        if not 0<=b<9:raise ValueError('Invalid action')
        self.steps+=1
        if self.output and (self.steps%24==1 or a!=b):
            with (self.output/'mpc-live.jsonl').open('a') as f:
                print(json.dumps(dict(wave=self.wave,calls=self.steps,blast=blast,radius=radius,armor=armor,regen=regen,offensive_calls=self.attack_calls,approaches=self.approaches,trades=self.trades,proposed=a,planned=b,searches=int(self.diag[1]),changes=int(self.diag[2]))),file=f)
        return b,None,probs[b].log()

import sys,ctypes as ct,json,numpy as np
from collections import deque
from pathlib import Path

from v4.streamer_projectiles import ShotTracker
D=Path(__file__).resolve().parents[2]/'bull-package'
sys.path[:0]=[str(D),str(D/'jepa'),str(D/'bull/attack')]
import small_net,world,live_refiner,offensive
from brotato_ai.domain.bull import shop_hit,explosion_points
class Movement(LivePredictor):
    def __init__(self,output=None):
        torch.set_num_threads(1)
        self.output=output
        self.wave=None
        self.steps=0
        self.tracker=ShotTracker()
        self.frame=np.empty((321,10),'f')
        self.diag=np.zeros(18,'f')
        self.stats=dict(max_hp=30,hp_regeneration=15,armor=10)
        self.attack=offensive.load().requires_grad_(False)
        self.attack_calls=self.approaches=self.trades=0
        self.zero=np.zeros((1,9,32),'f')
        self.past=deque(maxlen=24)
        self.model=small_net.load()
        self.jepa=world.restore()
        self.refiner=live_refiner.restore()
        for m in (self.model,self.jepa,self.refiner):m.eval().requires_grad_(False)
        self.lib=ct.CDLL(str(D/'bull_live.dll'))
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        self.lib.observe_live.argtypes=[f,ct.c_int,f,f,f,f,f]
        self.lib.pressure.argtypes=[f,f,f]
        self.lib.observe_live.restype=self.lib.pressure.restype=None
        self.lib.choose_live.argtypes=[ct.c_int,f,f,f]

    def update_build(self,build,stats):
        self.stats=dict(stats)
        self.stats.update(build.get("stats",{}))
        items=build.get("items",[])
        self.stats["generators"]=items.count("item_power_generator")

def pins():
    import hashlib
    files=[D/p for p in ('jepa/jepa.pt','jepa/temporal.pt','refine/refiner.pt','bull_live.dll','bull_live.c','bull/attack/attack.pt','bull/attack/offensive.py','bull/attack/attack.c','refine/refiner.py','last-model/action_transformer.py','mpc/plan.c','live_refiner.py','jepa/small_net.py','jepa/world.py')]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
