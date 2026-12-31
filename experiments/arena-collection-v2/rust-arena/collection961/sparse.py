"""Replay all unsampled campaigns with real detour opportunities, every decision window."""
from pathlib import Path
from data import *
EXTRA=ROOT/'runs/collection-coverage-96210001'
def missing():
    m=r.read(OUT/'complete.json');needed=[]
    for i,digest in enumerate(m['blocks']):
        path=OUT/f'block-{i}.json';assert sha(path)==digest
        info=r.read(path);assert sha(OUT/f'forks-{i}.npz')==info['hash']
        with np.load(OUT/f'forks-{i}.npz') as f:sampled=set(zip(f['seed'],f['arm']))
        needed.extend(q for q in info['rows'] if q['counts'][1]>0 and (q['seed'],ARMS.index(q['arm'])) not in sampled)
    return needed
def main():
    init()
    wanted=missing();pairs=[(g['seed'],ARMS.index(g['arm'])) for g in wanted]
    print('Represented by zero snapshots but eligible:',pairs,flush=True)
    EXTRA.mkdir(exist_ok=False)
    e=Experiment(load(),108)
    try:
        rows=e.play(pairs,10)
        assert rows==wanted,'Frozen trajectories changed'
        arrays=[np.concatenate(v) for v in zip(*e.taps)]
        fn=EXTRA/'sparse.npz'
        np.savez(fn,**dict(zip(('seed','arm','x','actions','state'),arrays)))
        print('Covered',len(arrays[0]),'snapshots; counterfactual replay order checks passed')
        r.save(EXTRA/'coverage.json',dict(script=sha(Path(__file__)),source=sha(OUT/'complete.json'),pairs=pairs,
            exact_episodes=True,hash=sha(fn),calls=e.calls,shops=e.shops,delta=e.delta,updates=0,mpc=False))
    finally:e.close()
if __name__=='__main__':main()
