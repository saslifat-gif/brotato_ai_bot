"""Replay-only comparison of moving warnings and animated poses on wave 12."""
from arena_audit import OUT,load,write,event_row
from arena_replay import slash_gap
from math import cos,sin,hypot
from statistics import median

def pose(o,age,arena):
    if arena:
        c,s=cos(o['rotation']),sin(o['rotation'])
        points=[(o['position']['x']+c*d,o['position']['y']+s*d,w,h)
                for d,w,h in zip((-115.5,-64.5,0,72,111.5),(30,79,136.5,88.5,44),(17,15,14,12,9.5))]
    else:
        points=[p[1:] for p in o['slash_frames']]
    u=max(0,min(3.999,age/.03))
    i=int(u)
    return [0]+[a+(b-a)*(u-i) for a,b in zip(points[i],points[i+1])]

def replay():
    hits=[h for h in load('trial-10M/match','hits') if h['frames'][-1]['wave']['number']==12]
    assert len(hits)==5 and sum(h['lost'] for h in hits)==66
    write('mantis-hits.csv',[event_row('trial-10M',h) for h in hits])
    pairs={}
    for h in hits:
        for f,g in zip(h['frames'],h['frames'][1:]):
            pairs[f['tick'],g['tick']]=f,g
    rows=[]
    for (start,end),(f,g) in sorted(pairs.items()):
        dt=(g['published_at_ms']-f['published_at_ms'])/1000
        future={o['runtime_id']:o for o in g['attack_indicators']}
        for o in f['attack_indicators']:
            rid=o['runtime_id']
            if rid not in future or len(o.get('slash_frames',[]))!=5:
                continue
            other=future[rid]
            dx,dy=(other['position'][k]-o['position'][k] for k in 'xy')
            vx,vy=(o['velocity'][k] for k in 'xy')
            row=dict(start=start,end=end,id=rid,ms=round(dt*1000),speed=round(hypot(vx,vy),2),
                     static_error=hypot(dx,dy),clock_error=hypot(dx-dt*vx,dy-dt*vy),
                     fixed_error=hypot(dx-vx/24,dy-vy/24),active=other['active'],
                     age_ms='',recorded_gap='',arena_gap='',forecast_gap='')
            if other['active'] and len(other.get('slash_frames',[]))==5:
                age=-other['slash_frames'][0][0]
                row.update(age_ms=age*1000,recorded_gap=slash_gap(g,other,pose(other,age,False)),
                           arena_gap=slash_gap(g,other,pose(other,age,True)))
                predicted_age=dt-o['slash_frames'][0][0]
                if 0<=predicted_age<.12:
                    projected=pose(o,predicted_age,True)
                    for i,k in enumerate('xy',1):
                        projected[i]+=dt*(o['velocity'][k]-f['player']['velocity'][k])
                    row['forecast_gap']=slash_gap(f,o,projected)
            rows.append(row)
    write('mantis-warnings.csv',rows)
    moving=[r for r in rows if r['speed']>0]
    print(len(rows),len(moving),len(set(r['id'] for r in moving)))
    print([median(r[k] for r in moving) for k in ('static_error','fixed_error','clock_error')])
    print([r for r in rows if r['end']==13325 and r['active']])
    print('active pairs',sum(r['active'] for r in rows))

if __name__=='__main__':
    replay()
