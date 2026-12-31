"""Validation queue. No training process reads these campaigns."""
from arena_mtl import *
from statistics import stdev
import psutil
from compare_mtl import OUT
VALID=ROOT/'runs/sick-mtl-eval-94410001'
V=list(range(94410001,94410257))
T=list(range(94510001,94511001))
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

def stop():
    if (VALID/'STOP').exists() or (RUN/'STOP').exists():raise SystemExit('Stop requested; no automatic restart')

def evaluate(e,ck,ids,dest,tag):
    folder=RUN/ck['checkpoint']
    assert r.read(folder/'checkpoint.json')==ck and not ck['fallback'] and not ck['mpc']
    assert sha(folder/'joint.pt')==ck['hash'] and sha(folder/'optimizer.pt')==ck['optimizer_hash']
    transfer(e.parts,r.weights(folder/'joint.pt'))
    dest.mkdir(exist_ok=False)
    rows=[]
    for i in range(0,len(ids),128):
        stop()
        start=e.count()
        games=e.play(ids[i:i+128],tag,False)
        block=list(map(record,games))
        assert e.count()-start==sum(x['ticks'] for x in block)
        r.save(dest/f'episodes-{i//128+1:02}.json',block)
        rows.extend(block)
        print(f"{tag} {len(rows)}/{len(ids)} | {sum(x['outcome']!='death' for x in rows)} victories | mean wave {mean(x['wave'] for x in rows):.2f}",flush=True)
    assert [x['seed'] for x in rows]==ids
    return score(rows)

def main(pid):
    VALID.mkdir(exist_ok=False)
    assert len(set(V+T))==1256 and min(V+T)>TRAIN+50000
    assert max(MAN['train_seeds']+r.read(BASE)['ids'])<TRAIN
    r.save(VALID/'protocol.json',dict(validation=V,testing=T,rule=RULE,source=RUN.name,supersedes='unused protocol sick-mtl-validation-94010001',hash=sha(Path(__file__)),
        survival='W6/W9 cleared, all starts as denominator',ci='95% Wilson rates and Student t mean wave',mpc=False,fallback=False))
    print('Sick MTL D5 | 256 fixed campaigns per checkpoint then 1000 untouched | waiting for pilot comparison, no GPU arena',flush=True)
    while not (OUT/'summary.json').exists():
        stop()
        if not psutil.pid_exists(pid) and not (OUT/'summary.json').exists():raise RuntimeError('Producer stopped before completion')
        time.sleep(4)
    stop()
    manifest=r.read(RUN/'manifest.json')
    assert manifest['pins']==pins() and manifest['parent']==SHA and not manifest['mpc']
    assert manifest['validation']==VAL and manifest['test']==TEST
    history=r.read(RUN/'training.json')
    assert len(history)==1 and history[0]['seeds']==list(range(ON,ON+64)) and set(s for ck in history for s in ck['seeds']).isdisjoint(V+T)
    assert r.read(OUT/'summary.json')['checkpoint']==history[0]['hash']
    assert set(V+T).isdisjoint(r.read(OUT/'manifest.json')['seeds'])
    init();torch.manual_seed(V[0])
    e=Engine(128)
    reports=[]
    try:
        for ck in history:
            i=ck['batch']
            q=evaluate(e,ck,V,VALID/ck['checkpoint'],f'VALIDATE {i:02}')
            entry=dict(generation=i,metrics=q,steps=ck['steps'],checkpoint=ck['checkpoint'],hash=ck['hash'],mpc=False,fallback=False)
            reports.append(entry)
            r.save(VALID/'validation.json',reports)
            print(f"VALIDATED {i:02} | {q['wins']}/256 wins | W6 {q['w6']}/256 | W9 {q['w9']}/256 | leader {max(reports,key=rank)['generation']}",flush=True)
        winner=max(reports,key=rank)
        r.save(VALID/'selected.json',dict(rule=RULE,selected=winner,validation=sha(VALID/'validation.json')))
        lock=sha(VALID/'selected.json')
        best=history[winner['generation']-1]
        assert winner['hash']==best['hash']==sha(RUN/best['checkpoint']/'joint.pt')
        assert pins()==manifest['pins']
        q=evaluate(e,best,T,VALID/'final','FINAL')
        assert sha(VALID/'selected.json')==lock and sha(RUN/best['checkpoint']/'joint.pt')==winner['hash']
        r.save(VALID/'final.json',dict(generation=winner['generation'],hash=winner['hash'],selected_hash=lock,metrics=q,mpc=False,fallback=False))
        print(f"FINAL {q['wins']}/1000 | W6 {q['w6']}/1000 | W9 {q['w9']}/1000 | mean wave {q['mean_wave']:.2f} | no deployment")
    finally:e.close()
if __name__=='__main__':main(int(sys.argv[1]))
