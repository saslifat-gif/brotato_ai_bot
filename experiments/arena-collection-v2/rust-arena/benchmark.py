"""Median wall time. Same-math forecast and separately labelled engine comparison."""
import math, platform, time, sys, json, gc
from statistics import median
import numpy as np
from arena import Wave,opening,HERE,ROOT
from fit import xy,speed,frames,read,folder,time as clock
from validate import lib

def python_forecast(actor,path):
    x,y,r,v,base,boost,ramp=actor
    walk=base*(1.5 if boost else 1.)
    age=min(10,max(0,math.floor((v-walk)/45.+.5)))+.5
    a,b=path
    dt=b[0]-a[0];u=(b[1]-a[1])/dt;w=(b[2]-a[2])/dt
    vx,vy=a[3],a[4];elapsed=0.;gap=math.inf
    while elapsed+1e-9<dt:
        h=min(1/60,dt-elapsed)
        px=a[1]+u*elapsed;py=a[2]+w*elapsed
        dx=px-vx/60-x;dy=py-vy/60-y
        rate=walk+45*min(10,math.floor(elapsed+age+1e-9))
        scale=rate/max(1e-10,math.sqrt(dx*dx+dy*dy))
        nx=max(0.,min(2048.,x+dx*scale*h))
        ny=max(0.,min(1536.,y+dy*scale*h))
        rx=x-px;ry=y-py;dx=nx-x-u*h;dy=ny-y-w*h
        f=min(1.,max(0.,-(rx*dx+ry*dy)/max(1e-12,dx*dx+dy*dy)))
        gap=min(gap,math.sqrt((rx+dx*f)**2+(ry+dy*f)**2)-r-21.)
        vx,vy=u,w;x,y=nx,ny
        elapsed+=h
    return x,y,gap

def timings(python,rust,n,repeats):
    runs={'python':[],'rust':[]}
    for i in range(repeats+1):
        items=[('python',python),('rust',rust)]
        if i%2:items.reverse()
        for name,call in items:
            gc.collect()
            ms=call()
            if i:runs[name].append(ms)
    a,b=(median(runs[k]) for k in ('python','rust'))
    return dict(n=n,python_ms=round(a,4),rust_ms=round(b,4),speedup=round(a/b,2),
                python_per_s=round(1000*n/a),rust_per_s=round(1000*n/b),times_ms=runs)

def exact(data):
    prepared=[]
    for a,b in zip(data,data[1:]):
        dt=clock(b)-clock(a)
        if not .4<=dt<=.6:continue
        follow={o['runtime_id']:o for o in b['enemies'] if o['id']=='pursuer'}
        for e in a['enemies']:
            if e['id']!='pursuer' or math.dist(xy(e),xy(a['player']))>850:continue
            q=follow.get(e['runtime_id'])
            if not q or math.dist(xy(e),xy(q))>950*dt+15 or q['contact_damage']<e['contact_damage']:continue
            actor=(*xy(e),e['radius'],speed(e),150.,e['contact_damage']==35,1)
            path=tuple((clock(s),*xy(s['player']),*xy(s['player'],'velocity')) for s in (a,b))
            prepared.append((actor,path))
    buffers=[(np.array(a,'d'),np.array(p,'d'),np.empty(3,'d')) for a,p in prepared]
    pointers=[(a.ctypes.data,p.ctypes.data,2,o.ctypes.data) for a,p,o in buffers]
    def py():
        t=time.perf_counter()
        ans=[python_forecast(a,p) for a,p in prepared]
        return 1000*(time.perf_counter()-t),ans
    def rs():
        t=time.perf_counter()
        for args in pointers:
            if lib.arena_forecast(*args):raise ValueError('probe')
        return 1000*(time.perf_counter()-t)
    rs();err=np.max(np.abs(np.array(py()[1])-np.array([o for _,_,o in buffers])))
    assert err<1e-6,err
    return dict(timings(lambda:py()[0],rs,len(prepared),11),max_abs_error=float(err))

def compare():
    from run import r,torch,loud_move,check
    from common_arena.battle import Battle
    from common_arena.economy import Build
    check()
    cfg=opening(44,17)
    saved=read(folder(44)/'builds.json')['16']
    samples=[s for s in frames(44) if s['wave']['number']==17]
    actions=[min(samples,key=lambda s:abs(clock(s)-i/24))['applied'] for i in range(288)]
    def baseline():
        b=Build(7);b.danger=5
        b.weapons=[('weapon_smg',int(k[-1])-1) for k in saved['weapons']]
        b.stats=cfg['stats'].copy()
        b.stats['range']-=b.effective()['range']-cfg['stats']['range']
        b.cash,b.bank,b.level=cfg['cash'],cfg['bank'],cfg['level']
        q=Battle(b,17,75400001)
        assert q.opening['hp']==73 and q.opening['speed']==639 and q.opening['damage']==[g['damage'] for g in cfg['weapons']]
        return q
    def one(rust,ai):
        obj=Wave(75400001,17,**cfg) if rust else baseline()
        if ai:
            policy=loud_move.Movement()
            torch.manual_seed(92371)
        prev=0
        try:
            t=time.perf_counter()
            for a in actions:
                if ai:
                    state=obj.state() if rust else obj.state
                    a=policy.predict(state,prev)[0]
                status=obj.step(a) if rust else obj.advance(a)
                if status:raise RuntimeError('Unequal tick budgets')
                prev=a
            return 1000*(time.perf_counter()-t)
        finally:
            if rust:obj.close()
    def bench(ai,reps):
        return timings(lambda:one(False,ai),lambda:one(True,ai),len(actions),reps)
    return dict(physics=bench(False,7),with_ai=bench(True,5))

if __name__=='__main__':
    data=[s for s in frames(45) if s['wave']['number']==17]
    result=dict(platform=platform.platform(),python=platform.python_version(),forecast=exact(data),**compare())
    for k in ['forecast','physics','with_ai']:print(k,{n:v for n,v in result[k].items() if n!='times_ms'})
    with (HERE/'speed.json').open('x') as f:json.dump(result,f,indent=2)
