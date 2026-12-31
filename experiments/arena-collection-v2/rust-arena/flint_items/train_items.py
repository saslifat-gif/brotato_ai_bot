"""Independent item-enabled 10M run, followed by a 64-seed weight-only test."""
import time,math,sys,gc,collections,json
from pathlib import Path
import market as m
from market import sw,t,f,game,FOLDER as D
from checks import tests
from flint_train import torch,save,digest

OUT=D.parent/'runs/flint-items10-85810001'
PARENT=D.parent/'runs/flint-jepa-85110001/candidate'
START,TEST=85810001,85910001
GOAL=10_000_000
def verify(rows):
    assert all(not (set(x['offered'])&set(m.SUMMARY['locked'])) for x in rows)
    assert all(m.ITEMS[k]['cap']<0 or n<=m.ITEMS[k]['cap'] for x in rows for k,n in x['items'].items())
    counts=collections.Counter()
    seen=collections.Counter()
    taken=collections.Counter()
    upgrades=collections.Counter()
    for x in rows:
        counts.update(x['pickups']);seen.update(x['offered']);taken.update(x['items']);upgrades.update(x['upgrades'])
    return dict(pickups=counts,offered=seen,acquired=taken,upgrades=upgrades)
def audit(d):
    idx=sw.read(d/'trained-index.json')
    ck=d/idx['checkpoint']
    meta=sw.read(ck/'trained/trained.json')
    rows=[q for p in sorted(d.glob('rollout-*.json')) for q in sw.read(p)]
    assert [q['seed'] for q in rows]==meta['train_seeds']==list(range(START,START+len(rows)))
    assert sum(q['ticks'] for q in rows)==idx['train_steps']==meta['steps']>=GOAL
    assert all(digest(ck/'trained'/k)==h for k,h in meta['hashes'].items())
    assert set(meta['train_seeds']).isdisjoint(range(TEST,TEST+64))
    data=verify(rows)
    save(OUT/'training-summary.json',dict(**idx,**data))
    print(f"Training complete | {meta['steps']:,} decisions | {len(rows)} campaigns | {len(data['acquired'])} different items acquired")
    print('Pickup totals:',dict(data['pickups']))
    return ck,meta

@torch.no_grad()
def compare(ck,meta):
    print('Paired test | 64 new seeds | same expanded items, pickups and wave 9 route.')
    engine=sw.Engine(128,4,{'loud':PARENT,'trained':ck})
    try:
        games=[game(seed,False,None,k) for seed in range(TEST,TEST+64) for k in ('loud','trained')]
        rows,n=t.play(engine,games,False,0,'ITEMS D5 PAIRED')
        a,b=rows[::2],rows[1::2]
        assert [x['seed'] for x in a]==[x['seed'] for x in b]==list(range(TEST,TEST+64))
        save(OUT/'paired-episodes.json',rows)
        save(OUT/'paired-items.json',dict(before=verify(a),after=verify(b)))
        gained=sum(x['outcome']=='death' and y['outcome']!='death' for x,y in zip(a,b))
        lost=sum(x['outcome']!='death' and y['outcome']=='death' for x,y in zip(a,b))
        N=gained+lost
        p=min(1.,2*sum(math.comb(N,i) for i in range(min(gained,lost)+1))/2**N)
        result=dict(before=sw.stats(a),after=sw.stats(b),gained=gained,lost=lost,paired_p=p,
                    hashes=meta['hashes'],parent=meta['parent'],fallback=False,
                    combined_ms_per_active_decision=float(sum(engine.timing))*1000/n)
        save(OUT/'evaluation.json',result)
        print(f"Final D5 | prior JEPA {result['before']['wins']}/64 | retrained {result['after']['wins']}/64 | gained {gained}, lost {lost} | p={p:.4f}")
        return result
    finally:engine.close()

def main():
    OUT.mkdir(exist_ok=False)
    start=time.monotonic()
    m.install()
    tests()
    sw.SOURCE=PARENT
    sw.parent=sw.read(PARENT/'trained/trained.json')
    assert all(digest(PARENT/'trained'/k)==h for k,h in sw.parent['hashes'].items())
    assert set(sw.parent['train_seeds']).isdisjoint(range(START,TEST+64))
    sw.OUT,sw.TRAIN,sw.VAL,sw.GOAL=OUT,START,TEST,GOAL
    torch.manual_seed(START)
    d=OUT/'training'
    d.mkdir()
    job=dict(trial=1,target=GOAL,offset=0,last=True,config=dict(move_lr=1.e-6,shop_lr=5.e-6))
    save(d/'job.json',job)
    save(OUT/'manifest.json',dict(job=job,goal=GOAL,training_start=START,test_start=TEST,holdout=64,
       parent=sw.parent['hashes'],catalog=m.SUMMARY,prior_route=sw.W9,fallback=False,
       imports={p.name:digest(p) for p in [D/k for k in ('catalog.json','items.dll','market.py','train_items.py','combat.cpp','weapons.inc','buffs.inc','items.cpp')]+[D.parent/'flint_train.py',D.parent/'flint100_worker.py']}))
    print('GHOST FLINT D5 | 10M movement and shopping | trusted offline JEPA parent | no live changes')
    print(m.SUMMARY['enabled'],'eligible items |',m.SUMMARY['upgrades'],'level-up cards | material, fruit, normal and legendary crate pickups')
    print('Training steps count active combat decisions only, ending on a complete batch.')
    sw.train(d,job)
    gc.collect()
    torch.cuda.empty_cache()
    ck,meta=audit(d)
    result=compare(ck,meta)
    save(OUT/'progress.json',dict(phase='done',steps=meta['steps'],seconds=time.monotonic()-start,
                                  checkpoint=str(ck.relative_to(OUT)),evaluation=result))
    print('Offline run finished. Live controls unchanged.')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        print('Stopped without retries:',repr(e),flush=True)
        raise
