"""Compare frozen wave transplants; not checkpoint validation or training."""
from evaluate import *
from csv import DictReader,DictWriter
from functools import lru_cache
import gzip,json,math
from statistics import median
@lru_cache(None)
def hp(k,w,boost,pct):
    buf=np.zeros(2,np.int32)
    api.values.argtypes=[I,I,I,ct.c_double,P]
    assert api.values(NAMES.index(k),w,boost,pct,buf.ctypes.data)==0
    return tuple(map(int,buf))
def audit():
    mismatches=Counter();count=0
    for w,fs in old.frames.items():
        for frame in fs:
            for o in frame['enemies']:
                count+=1
                k=o['id'];pair=(o['max_health'],o['contact_damage'])
                if not any(pair==hp(k,w,b,10 if w>=7 else 0) for b in range(1+int(w>=16))):
                    mismatches[k,w,pair]+=1
    print('HP / contact:',count,'mismatch',mismatches.most_common(5))
    assert not mismatches
    return count
def stats(z,w,arm):
    n=len(z);assert n==24
    return dict(wave=w,arm=arm,n=n,clears=sum(r['status']!=1 for r in z),
        seconds=mean(r['ticks'] for r in z)/24,damage=mean(r['damage'] for r in z),
        kills=mean(r['kills'] for r in z),income=mean(r['income'] for r in z),
        spawn=mean(r['spawned'] for r in z),roster=mean(r['observed'][0] for r in z),
        spit=mean(r['observed'][1] for r in z),bullets600=mean(r['observed'][4] for r in z),
        boss_end=sum(r['status']==3 for r in z),swings=mean(r['swings'] for r in z))
def main():
    original=sw.read(old.O/'manifest.json')
    now=sw.read(V/'manifest.json')
    assert now['checkpoint']==original['checkpoint']==digest(old.C/'joint.pt') and now['dll']==digest(DLL)
    assert all(digest(D/k if k!='compare.py' and k!='motion.json' else Path(old.__file__) if k=='compare.py' else OUT/k)==val for k,val in now['sources'].items())
    results={};arms=['natural','matched','recorded']
    for q in DictReader((old.O/'totals.csv').open()):
        if q['arm']=='formula':continue
        w=int(q['wave']);a='native' if q['arm']=='native' else 'v4_'+q['arm']
        results[w,a]={k:float(v) for k,v in q.items() if k not in ['wave','arm'] and v}
    par=0;calls=0
    for w in range(1,21):
        q=sw.read(V/f'w{w:02}.json')
        before=sw.read(ROOT/f'runs/cadence-check-90810001/w{w:02}.json')
        v4=sw.read(old.O/f'w{w:02}.json')
        assert q['setup']==v4['setup']
        assert len(q['rows'])==len(before['rows'])==72
        for a,b in zip(q['rows'],before['rows']):
            assert a['event']==b['event'] and a['seed']==b['seed'] and a['arm']==b['arm']
            if a['event']!='horde':
                assert a==b,(w,a['arm'],a['seed'])
                par+=1
            calls+=a['ticks']
        for arm in arms:
            z=[r for r in q['rows'] if r['arm']==arm]
            assert [r['seed'] for r in z]==[r['seed'] for r in v4['rows'] if r['arm']=='standard']
            results[w,arm]=stats(z,w,arm)
    assert calls==sw.read(V/'done.json')['policy_calls']
    print('unchanged non-horde cases',par,'calls',calls)
    cols=['seconds','damage','kills','income','spawn','roster','spit','bullets600','boss_end','swings']
    subset=[w for w in range(1,20) if w not in (7,14,18)]
    aggregate={}
    for arm in ('native','v4_standard','v4_recorded',*arms):
        s={k:sum(results[w,arm][k] for w in subset) for k in cols[:5]}
        for k in ('income','kills','damage','spawn'):
            s['mae_'+k]=mean(abs(results[w,arm][k]-results[w,'native'][k]) for w in subset)
        s['spitter_mean']=mean(results[w,arm]['bullets600'] for w in (4,5,8,11,13,15))
        s['w7']=results[7,arm]['clears']
        s['w20_seconds']=results[20,arm]['seconds']
        aggregate[arm]=s
        print(arm,{k:round(v,2) for k,v in s.items()})
    print('horde W11',[(k,round(results[11,k]['income'])) for k in ('native','v4_standard','v4_recorded','matched','recorded')])
    print('W8 shots',[(k,round(results[8,k]['bullets600'],2)) for k in ('native','v4_standard','v4_recorded','matched','recorded')])
    print('W17 damage',[(k,round(results[17,k]['damage'],2)) for k in ('native','v4_standard','v4_recorded','matched','recorded')])
    h=audit()
    with (V/'comparison.csv').open('x',newline='') as f:
        wr=DictWriter(f,fieldnames=['wave','arm','n','clears',*cols],extrasaction='ignore')
        wr.writeheader()
        for (w,a),row in sorted(results.items()):wr.writerow(dict(row,wave=w,arm=a))
    save(V/'summary.json',dict(waves=subset,metrics=aggregate,unchanged_non_horde=par,hp_checks=h))
if __name__=='__main__':main()
