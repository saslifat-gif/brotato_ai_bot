"""Frozen teacher trajectories. No optimizer, no student budget credit."""
from arena_mtl import *
DATA=ROOT/'runs/sick-mtl-teacher-93610001'
def collect():
    init()
    DATA.mkdir(exist_ok=False)
    hashes={k:sha(D/k) for k in ('arena_mtl.py','collect.py','network.py')}
    e=Engine(112,False)
    try:
        ids=list(range(TRAIN,TRAIN+96))+list(range(HOLD,HOLD+16))
        games=e.play(ids,'FROZEN teacher',True)
        info=dict(source=SHA,pins=hashes,updates=0,mpc_calls=0,fallback=False)
        for key,subset in [('fit',games[:96]),('hold',games[96:])]:
            rows=[record(g) for g in subset]
            q=metrics(rows)
            r.save(DATA/(key+'.json'),rows)
            combat,trade=arrays(subset)
            path=DATA/(key+'.pt')
            torch.save([[t.cpu() for t in a] for a in (combat,trade)],path)
            print(key,q['policy_calls'],'teacher decisions |',q['wins'],'/',len(rows),'| movement/shop samples',len(combat[0]),len(trade[0]),'| harm,kills,materials',combat[-1].mean(0).tolist())
            info[key]=dict(metrics=q,seeds=[g.seed for g in subset],sha=sha(path))
        assert e.count()==sum(info[k]['metrics']['policy_calls'] for k in ('fit','hold'))
        r.save(DATA/'complete.json',info)
    finally:e.close()
if __name__=='__main__':collect()
