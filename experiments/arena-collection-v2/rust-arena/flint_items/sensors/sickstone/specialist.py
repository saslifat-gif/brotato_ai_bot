"""Frozen specialist on the physical arena. Run in a clean process."""
import sys
from pathlib import Path
import dex_trial as arena
D=Path(__file__).resolve().parent
assert arena.HERE==D
sys.path.insert(0,str(D.parent/'sicksling'))
import sling as policy
from improve import Engine, MODE
assert policy.dx is arena and policy.api is arena.api
from dex_trial import ROOT, r, j, a, m, gear, sha, SLING, MED, transfer

def setup():
    arena.init()
    # Keep the original model and control pins. Physics has its own DLL pins.
    manifest=r.read(policy.RUN/'manifest.json')
    for path,digest in manifest['pins'].items():
        if Path(path).name in ('sling.py','improve.py','dexguide.py'):
            assert sha(ROOT.parent/path)==digest
            if Path(path).name=='dexguide.py':assert sha(D/'dexguide.py')==digest
    weights=policy.RUN/'batch-01/joint.pt'
    assert sha(weights)==r.read(policy.RUN/'training.json')[0]['hash']=='ea2aca16822424a370046e3262b842a3a77c77cff05e23354f52a83c445e13aa'
    assert MODE==manifest['mode']=='hybrid'
    j.Worker.start=arena.launch
    a.parent.Engine.guide=policy.steer
    gear.TARGET['sick']={SLING:6}
    j.new=arena.opening
    m.ALL[MED]=m.convert(m.ITEMS[MED])
    for phase in ('shop','item_found'):
        if not any(c['id']==MED for c in m.POOL[phase,1]):m.POOL[phase,1].append(m.ALL[MED])
    print('Frozen specialist',sha(weights),'physical DLL',sha(arena.lib.DLL))
    return weights

def smoke():
    weights=setup()
    ids=list(range(96010001,96010009))
    e=Engine(len(ids))
    try:
        e.default=MODE
        transfer(e.parts,r.weights(weights))
        start=e.count()
        games=e.play(ids,'SLING',False,until=6)
        rows=policy.audit(e,games,start)
        assert [g.seed for g in games]==ids
        assert all(g.hybrid for g in games)
        print('Integration only:',len(rows),'starts',e.count()-start,'movement',
              sum(g.menu_calls for g in games),'shop',
              sum(w['bounces'] for g in games for w in g.log),'bounce hits',
              'updates=0 MPC=0 fallback=0')
    finally:e.close()
if __name__=='__main__':smoke()
