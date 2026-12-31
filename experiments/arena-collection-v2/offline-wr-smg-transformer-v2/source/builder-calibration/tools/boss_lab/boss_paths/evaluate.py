import campaign as sim
import shop
import sys,csv
from pathlib import Path
def test(variant,first,n=128,save=None,counts=None):
    sim.lib.use_stance(int(variant in ('pause','combined','save_pause')))
    soldier=variant in ('soldier','soldier_base')
    choose=shop.policy()
    def factory(b,w,s,scale):
        def trade(levels,crates):
            fn=shop.visit
            if not soldier and variant not in ('original','pause'):
                from structure import structured_visit
                fn=structured_visit(variant)
            return ' '.join(fn(b,w,s,scale,levels,crates,choose))
        return trade
    sim.shop=factory
    loadout=(lambda: sim.Soldier(stop_to_fire=variant=='soldier')) if soldier else sim.Loadout
    rows=sim.campaign('large',first,n,1.0,save,counts,loadout)
    for r in rows:r['policy']=variant
    return rows
if __name__=='__main__':
    for variant in sys.argv[1:]:
        for seed in (6000,8000):
            rows=test(variant,seed)
            sim.write(f'{variant}-{seed}.csv',rows)
            print(variant,seed,'wins',sum(r['clear'] for r in rows if r['wave']==20),'passive',sum(r['income'] for r in rows)/128,flush=True)
