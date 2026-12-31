"""Frozen Match 047 diagnostic. Standard schedule and isolated component checks."""
import sys,time
from pathlib import Path
import motion_model as mm
from motion_model import *
from events import calendar,ELITES
from collections import Counter
from statistics import mean
sys.path.append(str(D.parent/'diagnose047'))
import compare as old
assert old.mm is mm
V=ROOT/'runs/cadence-check-91010001'
EVENTS={11:'horde',14:'monk',18:'gargoyle'}
with patch.object(base,'names',NAMES):
    old.obs={i:old.plans(i) for i in range(1,21)}
assert not any(p['unsupported'] for p in old.obs.values())
assert sw.read(old.O/'manifest.json')['checkpoint']==digest(old.C/'joint.pt')
def hook():
    api.snapshot.argtypes=[P,I,P];api.snapshot.restype=None
    orig=Controller.planner
    def monitor(self,games,w):
        self.acc=np.zeros((len(games),10),np.float64)
        clock=Counter()
        decide=orig(self,games,w)
        def step(lane,a,k,*args):
            if clock[a]%12==3:api.snapshot(lane.ptr,k,self.acc.ctypes.data+80*a)
            clock[a]+=1
            decide(lane,a,k,*args)
        return step
    Controller.planner=monitor

def wave(e,w,n,arms,offset,limit=0,reverse=False):
    pairs=[(arm,offset+100*w+i) for arm in arms for i in range(n)]
    if reverse:pairs.reverse()
    batch=games([p[1] for p in pairs])
    for x,(arm,seed) in zip(batch,pairs):
        details=old.prepare(x,w,'recorded' if arm=='recorded' else 'standard')
        if arm=='recorded':x.battle.recorded_spawns=True
        if arm=='matched':x.battle.events_override=EVENTS
    rows,_=e.combat(batch,w,limit=limit)
    for i,(x,r) in enumerate(zip(batch,rows)):
        assert x.routes[-1]['policy_calls']==r['ticks'] and x.routes[-1]['mpc_calls']==0
        assert 0<=r['kills']<=r['spawned']
        assert r['income']<=r['material_value_spawned']+r['bonus_cash']
        acc=e.acc[i]
        r.update(seed=x.seed,arm=pairs[i][0],observed=(acc[1:]/max(1,acc[0])).tolist(),
            event='horde' if x.battle.state['wave']['is_horde'] else ','.join(k['id'] for t,k,u,v in x.battle.spawns if k['is_elite'] or k['is_boss']))
    return rows,details
def schedules():
    summary=Counter()
    for s in range(10000):
        z=calendar(s)
        assert z==calendar(s) and len(z)==3
        assert [i in p for i,p in zip(z,((11,12),(14,15),(17,18)))]==[True]*3
        assert z[max(z)] in ELITES
        summary.update(z.values())
    assert set(summary)==set(ELITES)|{'horde'}
    print('10k seeded calendars:',summary)
    for w in range(1,21):
        for s in range(50):
            rows,h=schedule(META,profiles,s,w,80)
            assert h==(calendar(s).get(w)=='horde')
            assert all(0<=r[0]<META['timing']['waves'][str(w)]['duration'] for r in rows)
            assert all(a[0]<=b[0] for a,b in zip(rows,rows[1:]))
            assert sum(r[1]['is_boss'] for r in rows)==2*(w==20)
            assert sum(r[1]['is_elite'] for r in rows)==(calendar(s).get(w) in ELITES)
    print('1000 wave schedules verified')
@torch.no_grad()
def main():
    smoke=sys.argv[1]=='smoke'
    hook()
    if smoke:schedules()
    torch.manual_seed(90810001)
    net=make(training_stats(),old.C)
    if not smoke:
        V.mkdir(exist_ok=False)
        save(V/'manifest.json',dict(checkpoint=digest(old.C/'joint.pt'),original=digest(old.LIB),
            dll=digest(DLL),seed=old.seed,n=old.N,mpc=False,fallback=False,updates=0,
            sources={p.name:digest(p) for p in [D/'events.py',D/'motion_model.py',Path(__file__),Path(old.__file__),OUT/'motion.json']}))
    calls=0
    arms=['matched','recorded','natural']
    with session(net,learn=smoke) as e:
        for w in ([4,7,14,17,18,20] if smoke else range(1,21)):
            if smoke:
                a=wave(e,w,4,arms,90910001,240)[0]
                b=wave(e,w,4,arms,90910001,240,True)[0][::-1]
                assert a==b
                print('lanes + cloned futures',w,sum(r['ticks'] for r in a))
                continue
            rows,setup=wave(e,w,old.N,arms,old.seed)
            save(V/f'w{w:02}.json',dict(setup=setup,rows=rows))
            calls+=sum(r['ticks'] for r in rows)
            print(w,'clears, damage, income, kills, bullets600',[(sum(r['status']!=1 for r in z),*(round(mean(r[k] for r in z)) for k in ('damage','income','kills')),round(mean(r['observed'][4] for r in z),2)) for arm in arms if (z:=[r for r in rows if r['arm']==arm])],flush=True)
        if smoke:
            assert e.records and sum(len(g) for t in e.records for g in t.values())>0
        else:
            assert not e.records and not e.shop_samples
            save(V/'done.json',dict(policy_calls=calls,graph_delta=float(e.max_delta),mpc_calls=0,optimizer_updates=0,fallback=False))
        print('finished | max delta',e.max_delta,'MPC 0')
if __name__=='__main__':main()
