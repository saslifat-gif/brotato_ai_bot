"""Compare simple 83 ms pursuit forecasts. No controller or model imports."""
from builder_marathon_audit import MARATHON,OUT,check,rows
from builder_opening_recovery import frames,elapsed
from math import hypot,ceil
from statistics import median
import csv

def predict(t,o,h,mode):
    p=t['player']
    x,y=[o['position'][k] for k in 'xy']
    u,v=[o['velocity'][k] for k in 'xy']
    a,b=[p['position'][k] for k in 'xy']
    m,n=[p['velocity'][k] for k in 'xy']
    speed=hypot(u,v)
    gap=hypot(x-a,y-b)
    steps=ceil(h*60) if mode=='turn' else 1
    dt=h/steps
    for _ in range(steps):
        if mode!='linear':
            scale=speed/max(1,hypot(x-a,y-b))
            u,v=(a-x)*scale,(b-y)*scale
        dx,dy=x-a,y-b
        du,dv=u-m,v-n
        q=min(dt,max(0,-(dx*du+dy*dv)/max(1e-9,du*du+dv*dv)))
        gap=min(gap,hypot(dx+du*q,dy+dv*q))
        x+=dt*u
        y+=dt*v
        a+=dt*m
        b+=dt*n
    return x,y,round(gap-p['radius']-o['radius'],4)

def study(index):
    f=MARATHON/f'match-{index:03d}'
    check(all((f/k).is_file() for k in ('verified.json','terminal.json','finish.json')),'open recording')
    records=[]
    modes=['linear','aim','turn']
    seen=set()
    for h in frames(f,'hits'):
        last=h['frames'][-1]
        for j,t in enumerate(h['frames']):
            w=t['wave']['number']
            if w!=last['wave']['number']:continue
            candidates=[o for o in t['enemies'] if o['id']=='pursuer' and o['size_known']]
            def dist(o):
                return hypot(*(o['position'][k]-t['player']['position'][k] for k in 'xy'))
            if not candidates:continue
            o=min(candidates,key=dist)
            if dist(o)>140:continue
            final=t is last
            if not final:
                nxt=h['frames'][j+1]
                dt=elapsed(nxt)-elapsed(t)
                if not .025<=dt<=.12:continue
                target=next((a for a in nxt['enemies'] if a['runtime_id']==o['runtime_id'] and a['id']==o['id']),None)
                if not target:continue
            else:dt=.083
            key=(w,t['tick'],final)
            if key in seen:continue
            seen.add(key)
            row=dict(match=index,wave=w,tick=t['tick'],final=final,id=o['runtime_id'],seconds=round(dt,4))
            for mode in modes:
                x,y,g=predict(t,o,dt,mode)
                row[mode]=g if final else round(hypot(x-target['position']['x'],y-target['position']['y']),4)
            records.append(row)
    return records

if __name__=='__main__':
    data=[r for i in [5,2,3,4,1] for r in study(i)]
    for label,selected in [('005 W17',lambda r:r['match']==5 and r['wave']==17),
                           ('prior runs',lambda r:r['match']<5)]:
        for final in [True,False]:
            group=[r for r in data if r['final']==final and selected(r)]
            if group: print(label,final,len(group),[sum(r[m]<=0 for r in group) if final else median(r[m] for r in group) for m in ('linear','aim','turn')])
    for final,suffix in [(True,'gaps'),(False,'errors')]:
        with (OUT/f'pursuer-{suffix}.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(r for r in data if r['final']==final)
