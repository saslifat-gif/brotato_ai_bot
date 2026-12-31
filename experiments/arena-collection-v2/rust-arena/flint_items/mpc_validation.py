"""Separate read-only consumer of MPC search checkpoints. No training feedback."""
from pathlib import Path
import time,math
from statistics import mean,stdev
import mpc_train as p
from mpc_train import sw,save,torch,digest
BASE=p.OUT
OUT=BASE.parent/'flint-mpc-validation-87310001'
VAL=list(range(87310001,87310257))
TEST=list(range(87410001,87411001))
RULE='generation elite[0]; highest validation wins, then mean wave, lower damage per minute, earlier generation'
def wilson(k,n):
    z=1.959963984540054
    rate=k/n;d=1+z*z/n
    c=(rate+z*z/2/n)/d
    h=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/d
    return [max(0.,c-h),min(1.,c+h)]

def score(rows):
    n=len(rows)
    assert n in (256,1000)
    r=p.metrics(rows)
    for w in (6,9):
        r[f'w{w}']=sum(q['wave']>w for q in rows)
        r[f'w{w}_survival']=r[f'w{w}']/n
    assert r['wins']<=r['w9']<=r['w6']<=n
    # Two-sided Student-t 97.5th percentile, df 255 or 999.
    half=(1.96931057 if n==256 else 1.96234146)*stdev(q['wave'] for q in rows)/math.sqrt(n)
    r['ci95']=dict(win_rate=wilson(r['wins'],n),w6_survival=wilson(r['w6'],n),
        w9_survival=wilson(r['w9'],n),mean_wave=[r['mean_wave']-half,r['mean_wave']+half])
    return r

def rank(q):
    r=q['metrics']
    return r['wins'],r['mean_wave'],-r['damage_per_minute'],-q['generation']

def verify():
    s=sw.read(BASE/'manifest.json')
    assert s['frozen']==p.PINS and not s['fallback']
    for name,expected in s['hashes'].items():
        src=next(f for f in (p.D/name,p.T/name,p.M/name,p.M/'mpc'/name) if f.exists())
        assert digest(src)==expected,name
    excluded=set(range(p.START,p.TEST+64))|set(range(p.CHECK,p.CHECK+12))
    excluded.update(sw.read(p.tx.BLUE/'trained.json')['train_seeds'])
    excluded.update(sw.read(p.tx.OUT/'manifest.json')['seeds'])
    excluded.update(range(p.ft.START,p.ft.CHECK+128))
    assert not set(VAL)&set(TEST) and not excluded.intersection(VAL+TEST)
    assert len(set(VAL+TEST))==1256

def run(engine,folder,ids,costs,label):
    folder.mkdir()
    rows=[]
    params=[costs[k] for k in p.NAMES]
    for a in range(0,len(ids),128):
        if (OUT/'STOP').exists():raise SystemExit('Validation stopped at batch boundary.')
        seeds=ids[a:a+128]
        (block,),n=p.play(engine,seeds,[params],0,label+f' {a//128+1}/{math.ceil(len(ids)/128)}')
        assert n==sum(x['ticks'] for x in block)
        assert all(x['collector'] and x['revised'] for x in block)
        save(folder/f'episodes-{a//128+1:02}.json',block)
        rows.extend(block)
        print(f"{label} | {len(rows)}/{len(ids)} | wins {sum(x['outcome']!='death' for x in rows)} | mean wave {mean(x['wave'] for x in rows):.2f} | damage {mean(x['damage'] for x in rows):.1f}",flush=True)
    assert [r['seed'] for r in rows]==ids
    return score(rows)

@torch.no_grad()
def main():
    verify()
    OUT.mkdir(exist_ok=False)
    save(OUT/'protocol.json',dict(source=BASE.name,rule=RULE,validation=VAL,testing=TEST,
        code=digest(Path(__file__)),search_manifest=digest(BASE/'manifest.json'),frozen=p.PINS,
        ci='95% pointwise Wilson intervals for rates; Student t for mean wave reached',
        survival='all starts; W6 and W9 must be cleared',fallback=False))
    print('MPC | 256 fixed validation seeds per generation | 1000 separate final seeds | NO TRAINING')
    print(RULE)
    torch.manual_seed(VAL[0])
    p.g.setup()
    records=[]
    with p.changed(),p.session(128) as engine:
        for i in range(1,10001):
            f=BASE/f'gen-{i:02}'/'checkpoint.json'
            while not f.exists():
                if (BASE/'STOP').exists() or (OUT/'STOP').exists():raise SystemExit('Stop requested')
                time.sleep(5)
            ck=sw.read(f)
            assert ck['iteration']==i and ck['frozen']==p.PINS and not ck['fallback']
            assert not set(ck['training_seeds']).intersection(VAL+TEST)
            j=ck['elite'][0]
            assert ck['advantage'][j]==max(ck['advantage'])
            costs=ck['choices'][j]
            print(f'VALIDATION | generation {i:02} | best training candidate {j} | {ck["steps"]:,} training decisions',flush=True)
            folder=OUT/f'gen-{i:02}'
            r=run(engine,folder,VAL,costs,f'VAL G{i:02}')
            q=dict(generation=i,index=j,costs=costs,steps=ck['steps'],source=digest(f),metrics=r,
                   max_delta=float(engine.max_delta),fallback=False)
            save(folder/'validation.json',q)
            records.append(q)
            save(OUT/'validation.json',records)
            print(f"VALIDATED G{i:02} | win {r['wins']}/256 ({r['win_rate']:.1%}) | W6 {r['w6']}/256 W9 {r['w9']}/256 | wave {r['mean_wave']:.2f} | leader G{max(records,key=rank)['generation']:02}",flush=True)
            if ck['steps']>=ck['goal']:break
        assert len(records)==sw.read(BASE/'locked.json')['iterations']
        winner=max(records,key=rank)
        save(OUT/'selected.json',dict(rule=RULE,selected=winner,validation=digest(OUT/'validation.json')))
        locked=digest(OUT/'selected.json')
        verify()
        print(f"LOCKED generation {winner['generation']} | testing once on 1000 new campaigns")
        final=run(engine,OUT/'final',TEST,winner['costs'],'FINAL')
        assert digest(OUT/'selected.json')==locked
        save(OUT/'final.json',dict(generation=winner['generation'],selected_hash=locked,metrics=final,
            frozen=p.PINS,max_delta=float(engine.max_delta),fallback=False))
        print(f"FINAL {final['wins']}/1000 | W6 {final['w6']}/1000 W9 {final['w9']}/1000 | mean wave {final['mean_wave']:.2f} | offline only")

if __name__=='__main__':main()
