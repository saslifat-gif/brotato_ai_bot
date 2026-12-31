"""Motion-only diagnostic. First state and observed prior track, never the future enemy."""
from pathlib import Path
from statistics import mean
import ctypes as ct
import math, gzip, json, subprocess
import numpy as np

D=Path(__file__).resolve().parent
R=D.parent
def read(match,name):
    with gzip.open(R/'trial-marathon'/f'match-{match:03d}'/(name+'.jsonl.gz')) as f:
        for line in f:
            yield json.loads(line)

def xy(q,k='position'):
    return tuple(q[k][i] for i in 'xy')

def speed(e):
    return math.hypot(*xy(e,'velocity'))

def when(f):
    return 60-f['wave']['time_left']

def bodies(f):
    return {e['runtime_id']:e for e in f['enemies'] if e['id']=='pursuer'}

def continuous(a,b,dt):
    return (0<dt<=1.1 and b['contact_damage']>=a['contact_damage']
            and math.dist(xy(a),xy(b))<=950*dt+15)

def age(prior,f,e):
    # Use only observations preceding the forecast. A node may be pooled.
    t0=when(f);o=e
    for s,roster in reversed(prior):
        if when(s)>=t0-1e-6:continue
        prev=roster.get(o['runtime_id'])
        if not prev or not continuous(prev,o,t0-when(s)):break
        if speed(prev)>410 and speed(o)<245:break
        t0,o=when(s),prev
    return when(f)-t0

def forecast(lib,prior,fs,first,last):
    path=np.array([[when(f),*xy(f['player']),*xy(f['player'],'velocity')] for f in fs],dtype='d')
    elapsed=age(prior,fs[0],first)
    row=dict(tick=fs[-1]['tick'],age=elapsed,boost=first['contact_damage']==35)
    for mode,v,t in [('stock',330.,-1),('hold',speed(first),-1),('dynamic',150.,elapsed)]:
        spec=np.array([*xy(first),first['radius'],v,t,row['boost']],dtype='d')
        out=np.empty(3,dtype='d')
        overlap=lib.replay(path.ctypes.data,len(fs),spec.ctypes.data,out.ctypes.data)
        assert overlap in (0,1)
        row[mode]=dict(error=math.dist(out[:2],xy(last)),overlap=overlap,end_speed=out[2])
    return row

def summarize(rows):
    return dict(n=len(rows),**{k:dict(mean_error=mean(r[k]['error'] for r in rows),
                     overlaps=sum(r[k]['overlap'] for r in rows)) for k in ('stock','hold','dynamic')})

def compare(lib,match):
    data=[(s,bodies(s)) for s in read(match,'samples') if s['wave']['number']==17]
    windows=[];pairs=[]
    for h in read(match,'hits'):
        fs=h['frames'];last=fs[-1];p=last['player']
        if last['wave']['number']!=17 or h['lost']<=1:continue
        closest=min(last['enemies'],key=lambda e:math.dist(xy(p),xy(e))-e['radius'])
        assert closest['id']=='pursuer'
        track=[bodies(f).get(closest['runtime_id']) for f in fs]
        if not all(track) or not all(continuous(a,b,when(y)-when(x))
                for a,b,x,y in zip(track,track[1:],fs,fs[1:])):continue
        windows.append(forecast(lib,data,fs,track[0],closest))
    for j,((s,old),(f,new)) in enumerate(zip(data,data[1:])):
        dt=when(f)-when(s)
        if not .4<=dt<=.6:continue
        for key,e in old.items():
            if key not in new or not continuous(e,new[key],dt):continue
            if math.dist(xy(e),xy(s['player']))>850:continue
            pairs.append(forecast(lib,data[:j],(s,f),e,new[key]))
    return dict(prehit=summarize(windows),tracks=summarize(pairs),
                boosted_tracks=summarize([p for p in pairs if p['boost']]),windows=windows)

def main():
    zig=R/'.builder-compiler/ziglang/zig.exe'
    cmd=[zig,'cc','-target','x86_64-windows-gnu']
    subprocess.run([*cmd,'-std=c++17','-O3','-fno-exceptions','-fno-rtti','-ffp-contract=off',
        '-fno-fast-math','-mfma','-c','checks.cpp','-o','checks.o'],cwd=D,check=True)
    subprocess.run([*cmd,'-shared','checks.o','-o','checks.dll'],cwd=D,check=True)
    lib=ct.CDLL(str(D/'checks.dll'));P=ct.c_void_p
    lib.replay.argtypes=[P,ct.c_int,P,P];lib.replay.restype=ct.c_int
    line=lib.mechanics()
    assert not line,('mechanics failure at checks.cpp line',line)
    print('Mechanics passed')
    result={}
    for match in (38,44):
        row=result[str(match)]=compare(lib,match)
        print(match,{k:v for k,v in row.items() if k!='windows'})
    with (D/'motion.json').open('x') as fp:json.dump(result,fp,indent=2)
if __name__=='__main__':main()
