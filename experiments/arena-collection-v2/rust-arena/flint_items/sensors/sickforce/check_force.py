"""Fresh selection and locked test of frozen Sick SMG variants. Never retrain."""
from force import *
from statistics import stdev
import time
OUT=ROOT/'runs/sick-force-eval-95610001'
V=list(range(95610001,95610257))
T=list(range(95710001,95711001))
ARMS=['corrected','route','both']
RULE='Most wins, then higher mean wave, lower damage/minute (including drain), earlier checkpoint'
def rank(q):
    a=q['metrics']
    return (a['wins'],a['mean_wave'],-a['damage_per_minute'],-q['generation'])
def wilson(k,n):
    z=1.959963984540054
    rate=k/n;d=1+z*z/n
    c=(rate+z*z/2/n)/d
    h=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/d
    return [max(0.,c-h),min(1.,c+h)]
def score(rows):
    n=len(rows)
    assert n in (256,1000)
    q=metrics(rows)
    assert q['wins']<=q['w9']<=q['w6']<=n
    half=(1.96931057 if n==256 else 1.96234146)*stdev(x['wave'] for x in rows)/math.sqrt(n)
    q['ci95']=dict(win_rate=wilson(q['wins'],n),w6_survival=wilson(q['w6'],n),
        w9_survival=wilson(q['w9'],n),mean_wave=[q['mean_wave']-half,q['mean_wave']+half])
    return q


def inputs():
    return dict(checkpoint=sha(STATE),files={k:sha(D/k) for k in ('check_force.py','force.py','profiles.py')},
        engine=p.pins(),resources=profiles.limits,selected=sha(p.VALID/'selected.json'))

def check(e,key,ids,folder):
    folder.mkdir(exist_ok=False)
    rows=[]
    for i in range(0,len(ids),128):
        if (OUT/'STOP').exists():raise SystemExit('STOP at completed batch; no restart')
        seeds=ids[i:i+128]
        e.variants=[key]*len(seeds)
        start=e.count()
        block=[record(g) for g in e.play(seeds,folder.name+' '+key,False)]
        assert [x['seed'] for x in block]==seeds and e.count()-start==sum(x['ticks'] for x in block)
        assert all(v['applied_kb']==max(0,v['kb']) for x in block for v in x['waves'])
        assert not e.override and sha(STATE)==SHA
        r.save(folder/f'episodes-{1+i//128:02}.json',block)
        rows+=block
        q=metrics(rows)
        print(folder.name,key,len(rows),'/',len(ids),'| wins',q['wins'],'W11',q['w11'],'W17',q['w17'],
            '| mean wave %.3f | damage/min %.1f'%(q['mean_wave'],q['damage_per_minute']),flush=True)
    return score(rows)

def main():
    assert len(set(T+V))==1256 and min(T+V)>95510064
    p.init()
    assert sha(STATE)==SHA==r.read(p.VALID/'selected.json')['selected']['hash']
    assert r.read(p.RUN/'manifest.json')['pins']==p.pins()
    m.flags=flags
    OUT.mkdir(exist_ok=False)
    pins=inputs()
    r.save(OUT/'protocol.json',dict(inputs=pins,arms=ARMS,validation=V,testing=T,rule=RULE,
            ci='Wilson 95% rates; t mean wave',survival='cleared, all starts',optimizer_updates=0,mpc=False,fallback=False))
    e=Engine(128);transfer(e.parts,r.weights(STATE))
    print('Sick SMG D5 | 256 identical starts per arm then locked 1000 | no training |',SHA,flush=True)
    reports=[]
    try:
        for i,key in enumerate(ARMS,1):
            q=check(e,key,V,OUT/key)
            reports.append(dict(generation=i,variant=key,hash=SHA,metrics=q))
            r.save(OUT/'validation.json',reports)
            print('VALIDATED',key,q['wins'],'/256',flush=True)
        choice=max(reports,key=rank)
        assert inputs()==pins
        r.save(OUT/'selected.json',dict(rule=RULE,selected=choice,hash=sha(OUT/'validation.json')))
        lock=sha(OUT/'selected.json')
        print('LOCKED',choice['variant'],lock,flush=True)
        q=check(e,choice['variant'],T,OUT/'final')
        assert inputs()==pins and sha(OUT/'selected.json')==lock
        r.save(OUT/'final.json',dict(variant=choice['variant'],hash=SHA,lock=lock,metrics=q,mpc=False,fallback=False,optimizer_updates=0))
        print('FINAL',choice['variant'],q['wins'],'/1000 | bosses',q['boss'],'timer',q['timer'],'| 95% CI',q['ci95'],flush=True)
    finally:e.close()
if __name__=='__main__':main()
