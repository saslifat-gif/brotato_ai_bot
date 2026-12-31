"""Frozen sampling of support targets from the corrected physics. No optimization."""
from motion_source import *
@torch.no_grad()
def main():
    torch.manual_seed(SUPPORT)
    ck,last=parent()
    print("Final training checkpoint:",ck.name,last["hash"],"|",last["steps"],"parent decisions")
    net=make(training_stats(),ck)
    seeds=list(range(SUPPORT,SUPPORT+64))
    CAL.mkdir(exist_ok=False)
    print('CADENCE 5.1 | Refreshing 4096 forecast examples | frozen | 0 training steps')
    with session(net,True,True) as e:
        rows,n=g.t.play(e,games(seeds),False,0,'SUPPORT')
        g.b.joblib.verify(rows)
        metrics=report(rows)
        metrics.update(motion_totals(rows))
        rec=[r for wave in e.records for block in wave.values() for r in block]
        x,y,ids=[torch.from_numpy(np.concatenate([r[j] for r in rec])) for j in [0,1,5]]
        assert y.shape==(len(x),9,4,12) and len(x)>=MEM and set(ids.tolist())==set(range(64))
        assert metrics['policy_calls']==n and not metrics['mpc_calls']
        ix,actions=support(len(x))
        path=CAL/'memory.pt'
        torch.save(dict(x=x[ix],y=y[ix],actions=actions),path)
        save(CAL/'support.json',dict(seed=seeds,decisions=n,states=len(x),samples=MEM,metrics=metrics,
            hash=digest(path),dll=digest(DLL),source=digest(Path(__file__)),model=digest(D/'motion_model.py'),events=digest(D/'events.py'),
            start=last['hash'],parent=ck.name,optimizer_updates=0,fallback=False))
        print('SUPPORT READY |',n,'frozen decisions |',len(x),'states | MPC 0')
if __name__=='__main__':main()
