"""Read-only telemetry comparisons; run after compare.py full."""
from compare import *
from functools import lru_cache
from statistics import median
from csv import DictWriter
@lru_cache(None)
def hp(k,w,boost,pct):
    buf=np.empty(2,np.int32)
    api.values.argtypes=[I,I,I,ct.c_double,P]
    assert api.values(base.names.index(k),w,boost,pct,buf.ctypes.data)==0
    return tuple(map(int,buf))
def native(w):
    s=frames[w]
    q=waves[w]
    tally=Counter();bad=Counter();tot=0;missing=Counter()
    for f in s:
        pos=f['player']['position']
        tally['roster']+=f['counters']['roster_count']
        tally['hidden']+=max(0,f['counters']['roster_count']-len(f['enemies']))
        for a in f['enemies']:
            k=a['id']
            if k=='spitter':
                tally['spit']+=1
                if math.dist([a['position'][c] for c in ('x','y')],[pos[c] for c in ('x','y')])<=700:tally['range']+=1
            if k not in base.names:missing[k]+=1;continue
            v=(a['max_health'],a['contact_damage']);pct=10 if w>=7 else 0
            tot+=1
            if v!=hp(k,w,0,pct) and not (w>=16 and v==hp(k,w,1,pct)):
                bad[k,v,hp(k,w,0,pct),hp(k,w,1,pct)]+=1
        for o in f['projectiles']:
            p=o['position']
            if o.get('hostile',True) and o.get('id','').endswith('/enemy_projectile.tscn') and 0<=p['x']<=f['arena']['width'] and 0<=p['y']<=f['arena']['height']:
                tally['bullets']+=1
                if round(math.hypot(*o['velocity'].values()))==600:tally['bullets600']+=1
        tally['warnings']+=len(f['attack_indicators'])
    return dict(wave=w,arm='native',n=1,clears=1,seconds=q['combat_seconds'],damage=q['damage'],kills=q['kills'],income=q['cash']-q['start_cash'],spawn=obs[w]['peak'],**{k:tally[k]/len(s) for k in ['roster','spit','range','bullets','bullets600','warnings','hidden']},hp_total=tot,hp_mismatch=sum(bad.values()),missing=sum(missing.values())),bad
def sim(w,arm,rows):
    avg=lambda key:mean(r[key] for r in rows)
    metrics=['roster','spit','range','bullets','bullets600','warnings']
    out=dict(wave=w,arm=arm,n=len(rows),clears=sum(r['status']!=1 for r in rows),seconds=avg('ticks')/24,damage=avg('damage'),kills=avg('kills'),income=avg('income'),spawn=avg('spawned'),**{k:mean(r['observed'][i] for r in rows) for i,k in enumerate(metrics)},boss_end=sum(r['status']==3 for r in rows),swings=avg('swings'),casts=avg('enemy_bullets'))
    for key in ['damage','kills','income']:
        out[key+'_rate']=60*out[key]/out['seconds']
    return out
def main():
    result=[];errors={}
    for w in waves:
        a,err=native(w)
        for k in ['damage','kills','income']:a[k+'_rate']=60*a[k]/a['seconds']
        result.append(a)
        if err:errors[w]={str(k):v for k,v in err.most_common()}
        path=O/f'w{w:02}.json'
        if not path.exists():continue
        q=sw.read(path)
        for arm in ['standard','recorded','formula']:
            rows=[r for r in q['rows'] if r['arm']==arm]
            if rows:result.append(sim(w,arm,rows))
    print('hp',sum(r.get('hp_total',0) for r in result),'mismatch',sum(r.get('hp_mismatch',0) for r in result),'missing',sum(r.get('missing',0) for r in result))
    print(str(errors)[:700])
    for x in result:
        if x['arm'] in ['standard','formula'] and x['wave'] not in (11,14,17,18,19,20):continue
        print(x['wave'],x['arm'],x['clears'],*(round(x[k],2) for k in ['seconds','damage','kills','income','spawn','roster','spit','range','bullets600','warnings']),x.get('boss_end',''))
    if len(result)==76:
        with (O/'totals.csv').open('x',newline='') as fp:
            wr=DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in result for k in r)))
            wr.writeheader();wr.writerows(result)
        save(O/'mismatch.json',errors)
if __name__=='__main__':main()
