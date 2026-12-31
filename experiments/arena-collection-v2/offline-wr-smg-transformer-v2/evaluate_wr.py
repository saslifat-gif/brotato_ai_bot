"""Use the same offer Transformer for the original synthetic arena."""
from pathlib import Path
import os,sys,argparse
from wr_policy import *
sys.path.insert(0,str(D/'well_rounded/training'))
from collect import collect
import run_shop
from controller import ev
def install():
    net=load()
    original=ev.shop.visit
    checks=Counter()
    def visit(b,w,s,scale,levels,crates,choose):
        def choose_offer(x,valid,b,w,prices,free,roll):
            build=Build(w,tuple(b.weapons),b.stats,Counter(),max(1,b.stats['max_hp']))
            acts=[simple_action(i,prices[i],free) for i in valid]
            idx,_=decide(net,(build,b.cash,roll,prices[15],free,acts))
            key=valid[idx]
            assert key in valid and prices[key]<=b.cash
            checks[ev.shop.NAMES[key]]+=1
            return key
        return original(b,w,s,scale,levels,crates,choose_offer)
    ev.shop.visit=visit
    return checks
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--round',type=int,choices=(1,2),default=1)
    p.add_argument('--policy',choices=('transformer','baseline'),default='transformer')
    p.add_argument('--seed',type=int,default=6820000)
    p.add_argument('--count',type=int,default=64)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    model=D/f'well_rounded/training/rollouts/round-{a.round}'
    checks=install() if a.policy=='transformer' else None
    folder=a.output.resolve()
    folder.mkdir(exist_ok=False,parents=True)
    collect(folder,a.seed,a.count,str(model),False)
    if checks is not None:assert sum(checks.values())>0
    import hashlib
    ck=D/'wr-shop.pt' if checks is not None else D/'shop256/transformer.pt'
    manifest=dict(seed=a.seed,n=a.count,policy=a.policy,round=a.round,decisions=checks,
        hashes={p.relative_to(D).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [ck,model/'temporal.pt',model/'jepa.pt',D/'refine/refiner.pt']})
    (folder/'policy.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
