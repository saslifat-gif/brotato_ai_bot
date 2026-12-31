"""Frozen Sick D5 controller comparison, no trainer, no live adapter."""
import sys,ctypes as ct
from compile_rush import D,ROOT,OUT,DLL,sha
sys.path.insert(0,str(D.parent/'sick11'))
import joint10 as j
import trial
from joint10 import np,r,torch,mean,Path
from statistics import median
from math import comb
P,I=ct.c_void_p,ct.c_int
ARM=('baseline','rush','early','adaptive')
O=ROOT/'runs/sick-rush-paired-93010001'
SEEDS=list(range(93010001,93010033))
K=j.RUN/'batch-07'
STATE=K/'joint.pt'
SHA='290bbc1282f4c38d60d5151912b2d11d9a9bce195314f30eedf40c9b96038f44'
api=ct.CDLL(str(DLL))

def init():
    assert r.read(j.RUN/'manifest.json')['pins']==j.pins()
    assert r.read(j.RUN/'training.json')[-1]['hash']==sha(STATE)==SHA
    pins=r.read(OUT/'pins.json')
    assert pins['dll']==sha(DLL) and all(sha(D/k)==v for k,v in pins['src'].items())
    # Bind all native functions in this process to ONE new library, before creating lanes.
    j.API=trial.API=api
    j.init()
    assert trial.native.native is j.batch.native is trial.m.lib is api
    api.rush.argtypes=[P,I,P,P,P,P,P,P];api.rush.restype=None
    api.earnings.argtypes=[P,I,P];api.earnings.restype=None
    assert api.rush_tests()==0

class Engine(j.Engine):
    def guide(self,games,w,obs,adj):
        active=np.full(len(games),int(w>=11),np.int32)
        cfg=np.asarray([(1.8,2.2,8.,4.,1.,.65) if w>=11 else j.style(w)]*len(games),'d')
        modes=dict(baseline=0,rush=1,early=int(w<=10),adaptive=1 if w<=10 else 2)
        mode=np.asarray([modes[g.variant] if w<20 else 0 for g in games],np.int32)
        self.stats=np.zeros((len(games),4),np.int32)
        def steer(lane,a,k):
            api.rush(lane.ptr,k,adj.ctypes.data+36*a,cfg.ctypes.data+48*a,obs.ctypes.data+4*a*j.native.WIDTH,
                  active.ctypes.data+4*a,mode.ctypes.data+4*a,self.stats.ctypes.data+16*a)
        return steer
    def wave(self,games,w,learn):
        assert not learn and all(g.arm=='both' for g in games)
        if w==1:
            for g,v in zip(games,self.variants):g.variant=v
        steps=super().wave(games,w,False)
        for lane,a,k in self.blocks:
            for i in range(k):
                z=np.empty(3,np.int32)
                api.earnings(lane.ptr,i,z.ctypes.data)
                v=games[a+i].log[-1]
                assert 0<=z[1]<=z[0],(g.seed,w,z,v)
                # Death returns before the end-of-wave bag transfer.
                if v['status']!=1:assert v['bank']>=z[0]-z[1],(g.seed,w,z,v)
                v.update(zip(('generated','collected','pickups'),map(int,z)))
                v.update(zip(('targets','crowded','redirect','exposed'),map(int,self.stats[a+i])))
        return steps

def report(rows):
    out=j.metrics(rows)
    for w in (6,9,10,11,17):
        z=[q['waves'][w-1] for q in rows if len(q['waves'])>=w]
        if not z:continue
        rate=sum(a['collected'] for a in z)/max(1,sum(a['generated'] for a in z))
        out['wave'+str(w)]=dict(n=len(z),clear=sum(a['status']!=1 for a in z),rate=rate,
            contact_and_hazards=mean(a['damage']-a['drain_hp'] for a in z),
            **{k:mean(a[k] for a in z) for k in ('bank','generated','collected','income','leech_hp','kills','hp','redirect','exposed')})
    out['mean_income_through_10']=mean(sum(a['income'] for a in q['waves'][:10]) for q in rows)
    out['mean_damage_through_10_ex_drain']=mean(sum(a['damage']-a['drain_hp'] for a in q['waves'][:10]) for q in rows)
    return out

def main():
    init()
    O.mkdir(exist_ok=False)
    r.save(O/'manifest.json',dict(arms=ARM,seeds=SEEDS,parent=SHA,controller=sha(D/'compare.py'),dll=sha(DLL),
        parent_sources=j.pins(),mpc=False,fallback=False,optimizer_updates=0))
    e=Engine(128,workers=4)
    try:
        j.transfer(e.parts,r.weights(STATE))
        e.variants=[a for a in ARM for s in SEEDS]
        games=e.play(SEEDS*len(ARM),'RUSH')
        data={a:[j.record(g) for g in games if g.variant==a] for a in ARM}
        for key,rows in data.items():
            assert [x['seed'] for x in rows]==SEEDS
            r.save(O/(key+'.json'),rows)
    finally:e.close()
    for a,b,c in zip(data['rush'],data['early'],data['adaptive']):
        assert a['waves'][:10]==b['waves'][:10]==c['waves'][:10]
    assert sha(STATE)==SHA
    reports={k:report(rows) for k,rows in data.items()}
    for key,q in reports.items():
        x,y=data['baseline'],data[key]
        plus=sum(a['outcome']=='death' and b['outcome']!='death' for a,b in zip(x,y))
        minus=sum(a['outcome']!='death' and b['outcome']=='death' for a,b in zip(x,y))
        n=plus+minus
        q.update(new_wins=plus,lost_wins=minus,paired_p=min(1,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n))
        print(key, {k:round(q[k],2) for k in ['wins','w6','w9','w11','w17','mean_wave','mean_income_through_10',
            'mean_damage_through_10_ex_drain','new_wins','lost_wins']})
    r.save(O/'summary.json',reports)
if __name__=='__main__':main()
