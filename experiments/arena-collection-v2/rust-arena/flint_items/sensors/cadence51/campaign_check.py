"""Small frozen natural-campaign integration check. No checkpoint selection."""
from motion_model import *
from events import calendar
from collections import Counter
C=ROOT/'runs/flint-strike1-resume-90610001/batch-03'
O=ROOT/'runs/cadence-integration-91110001'
@torch.no_grad()
def main():
    torch.manual_seed(91110001)
    assert sw.read(ROOT.parent/'trial-marathon/match-047/joint_strike.json')['checkpoint']==digest(C/'joint.pt')
    seeds=list(range(91110001,91110013))
    O.mkdir(exist_ok=False)
    net=make(training_stats(),C)
    with session(net,learn=False) as e:
        rows,n=g.t.play(e,games(seeds),False,0,'FROZEN')
        g.b.joblib.verify(rows)
        metrics=report(rows)
        assert not e.records and not e.shop_samples
        assert n==metrics['policy_calls'] and not metrics['mpc_calls']
        assert e.menu_calls==metrics['shop_calls']
        assert [x['seed'] for x in rows]==seeds
        save(O/'rows.json',rows)
        save(O/'checks.json',dict(steps=n,shop=e.menu_calls,events=[calendar(s) for s in seeds],
            model=digest(C/'joint.pt'),dll=digest(DLL),fallback=False,optimizer_updates=0,metrics=metrics))
        print('Verified frozen combat and legal shopping:',n,e.menu_calls,'MPC 0')
if __name__=='__main__':main()
