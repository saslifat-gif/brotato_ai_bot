"""Independent wave and short-track diagnostics. Do not interpret as native wins."""
from collections import Counter
import ctypes as ct
from statistics import mean,median
import math,hashlib,json
import numpy as np
from arena import lib,P,Z,I,PROFILE
from fit import HERE,frames,checked,read,xy,time,speed,HOLDOUT

lib.arena_forecast.argtypes=[P,P,Z,P];lib.arena_forecast.restype=I

def replay(fs,first,mode):
    v=speed(first)
    ramp=mode=='dynamic' and first['id']=='pursuer'
    base=150 if ramp else 330 if mode=='stock' and first['id']=='pursuer' else v
    a=np.array([*xy(first),first['radius'],v,base,ramp and first['contact_damage']==35,ramp],dtype='d')
    path=np.array([[time(f),*xy(f['player']),*xy(f['player'],'velocity')] for f in fs],dtype='d')
    out=np.zeros(3,dtype='d')
    if lib.arena_forecast(a.ctypes.data,path.ctypes.data,len(fs),out.ctypes.data):raise ValueError('Invalid path')
    return out
def predict(fs,first,last):
    row={}
    for mode in ['stock','hold','dynamic']:
        x,y,gap=replay(fs,first,mode)
        row[mode]=dict(error=round(math.dist((x,y),xy(last)),3),gap=round(float(gap),3))
    return row

def motion(num):
    seq=[f for f in frames(num) if f['wave']['number']==17]
    res=[]
    for a,b in zip(seq,seq[1:]):
        dt=time(b)-time(a)
        if not .4<=dt<=.6:continue
        follow={o['runtime_id']:o for o in b['enemies'] if o['id']=='pursuer'}
        for e in a['enemies']:
            if e['id']!='pursuer' or math.dist(xy(e),xy(a['player']))>850:continue
            q=follow.get(e['runtime_id'])
            if not q or math.dist(xy(e),xy(q))>950*dt+15 or q['contact_damage']<e['contact_damage']:continue
            res.append(predict([a,b],e,q))
    hits=[]
    for event in frames(num,'hits'):
        fs=event['frames'];f=fs[-1]
        if f['wave']['number']!=17 or event['lost']<=1:continue
        last=min(f['enemies'],key=lambda e:math.dist(xy(f['player']),xy(e))-e['radius'])
        track=[next((e for e in s['enemies'] if (e['id'],e['runtime_id'])==(last['id'],last['runtime_id'])),None) for s in fs]
        if not all(track):continue
        p=predict(fs,track[0],last)
        hits.append(dict(time=time(f),nearest=last['id'],lost=event['lost'],**p))
    return dict(tracks=len(res),mean_error={k:round(mean(q[k]['error'] for q in res),2) for k in res[0]},hits=hits)

def audit(num,file):
    raw=read(HERE/file)
    assert raw['opening']==num and raw['calibration']==hashlib.sha256((HERE/'profile.json').read_bytes()).hexdigest()
    rows=raw['records'];assert len({r['seed'] for r in rows})==len(rows)
    assert all(r['wave']==17 and r['kills']+r['enemies']==r['spawned'] and r['outcome'] in ('death','timer_clear') for r in rows)
    assert raw['movement_calls']==sum(r['ticks'] for r in rows)
    actual=read(checked(num)/'verified.json')['final_wave']
    if num==HOLDOUT:
        assert str(num) not in PROFILE['fit_sources']
        active=read(checked(num)/'settings.json')['weights']
        assert all(active[k]==v for k,v in raw['model'].items())
    return dict(source='offline Rust vs recorded native',held_out=num==HOLDOUT,match=num,
        native={k:actual[k] for k in ('wave','combat_seconds','outcome','damage','kills')},
        simulations=len(rows),clears=sum(r['outcome']=='timer_clear' for r in rows),
        median={k:round(median(r[k] for r in rows),3) for k in ['elapsed','damage','kills','income','hp']},
        motion=motion(num))

if __name__=='__main__':
    summary=[audit(44,'fit44.json'),audit(45,'holdout45.json')]
    for r in summary:print(r['match'],r['native'],r['clears'],r['median'],r['motion'])
    with (HERE/'validation.json').open('x') as f:json.dump(summary,f,indent=2)
