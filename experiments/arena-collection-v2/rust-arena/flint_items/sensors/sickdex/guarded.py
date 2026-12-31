"""Matched sensitivity: original Sick movement costs without rush pickup redirection."""
from dex_trial import *
from dex_trial import api
import dex_trial as dx

class Guard(Engine):
    def guide(self,games,w,obs,adj):
        for g in games:g.variant='baseline'
        return super().guide(games,w,obs,adj)

def compare():
    init()
    prior=r.read(OUT/'manifest.json')
    assert prior['checkpoint']==SHA and prior['dll']==sha(lib.DLL)
    assert all(sha(HERE/k)==v for k,v in prior['pins'].items())
    dest=ROOT/'runs/sick-dex-guard-94610001'
    dest.mkdir(exist_ok=False)
    r.save(dest/'manifest.json',dict(**prior,script=sha(Path(__file__)),mode='rush disabled; retain W11 evade'))
    j.Worker.start=launch
    gear.TARGET['sick']={SLING:6}
    j.new=opening
    m.ALL[MED]=m.convert(m.ITEMS[MED])
    for phase in ('shop','item_found'):
        if not any(c['id']==MED for c in m.POOL[phase,1]):m.POOL[phase,1].append(m.ALL[MED])
    ids=prior['seeds']
    e=Guard(len(ids))
    e.dex=True
    try:
        transfer(e.parts,r.weights(STATE))
        start=e.count()
        games=e.play(ids,'DEX guarded',False)
        rows=list(map(record,games))
        assert e.count()-start==sum(r['ticks'] for r in rows) and not e.override
        assert all(not v['redirect'] for q in rows for v in q['waves'])
        assert [g.seed for g in games]==ids
        r.save(dest/'dex.json',rows)
        q=summary(rows)
        r.save(dest/'summary.json',q)
        print(q,flush=True)
    finally:e.close()
if __name__=='__main__':compare()
