"""Isolated process using pinned rush DLL, no native ABI modifications."""
import sys,math,time,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'sickmerge'))
import train as parent
from train import j,r,torch,np,sha,batch,ROOT,ThreadPoolExecutor,record,metrics,transfer,MAN,BASE
from network import Network
from statistics import mean
TRAIN,HOLD,ON,PAIR,VAL,TEST,SMOKE=[k*100000+10001 for k in range(936,943)]
RUN=ROOT/'runs/sick-mtl-93610001'
VALID=ROOT/'runs/sick-mtl-validation-94010001'
SOURCE=parent.RUN/'batch-06/joint.pt'
SHA='74f523c2973075b7fea46fab811e5575568fd51543b4afda5893ec33985ed960'
api=parent.rush.api
reference_cost=batch.cost
def inference(net,x):
    return net.cost(x) if isinstance(net,Network) else reference_cost(net,x)

def pins():
    paths=[D/k for k in ('arena_mtl.py','network.py','pilot.py','validate.py','charts.py')]
    paths += [SOURCE,parent.RUN/'manifest.json',parent.RUN/'training.json',ROOT.parent/'trial-marathon/match-049/sick_rush.json']
    return {**parent.pins(),**{str(p.relative_to(ROOT.parent)):sha(p) for p in paths}}
def init():
    parent.init()
    assert r.read(parent.RUN/'manifest.json')['pins']==parent.pins()
    assert sha(SOURCE)==SHA==r.read(parent.RUN/'training.json')[-1]['hash']==r.read(ROOT.parent/'trial-marathon/match-049/sick_rush.json')['checkpoint']
    assert batch.cost is reference_cost and api is batch.native is j.native.native
    batch.cost=inference
    torch.manual_seed(TRAIN)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.mha.get_fastpath_enabled()
    assert TRAIN>parent.SMOKE+50000 and VAL>ON+50000

class Engine(parent.Engine):
    def __init__(self,n,student=True,workers=4):
        self.student=student
        if student:
            net=Network().cuda().eval().requires_grad_(False)
            net.counts()
            self.parts={'network':net}
            self.shop=net.shop
            self.models={'sick':net}
            self.n=n;self.workers=min(n,workers)
            with torch.no_grad():self.gpu=batch.GPU(self.models,n)
            self.lanes=[j.Worker(math.ceil(n/self.workers),i) for i in range(self.workers)]
            self.pool=ThreadPoolExecutor(max_workers=self.workers)
            self.sizes=[];self.timing=np.zeros(4);self.override=0;self.max_delta=0
            self.menu_calls=0
        else:
            super().__init__(n,workers)
            transfer(self.parts,r.weights(SOURCE))
    def guide(self,games,w,obs,adj):
        steer=super().guide(games,w,obs,adj)
        if not self.tapping:return steer
        # Read cumulative totals before the sampled action. Each worker
        # owns a disjoint lane block. Do not feed counters back into policy.
        clock=[0]*len(games)
        slots=[[i for i,g in enumerate(games) if (g.seed+w)%8==t] for t in range(8)]
        def tap(lane,a,k):
            t=clock[a];clock[a]+=1
            row=np.empty(31,'d');cnt=np.empty(4,np.int32);gold=np.empty(3,np.int32)
            for i in slots[t%8]:
                if not a<=i<a+k:continue
                api.result(lane.ptr,i-a,row.ctypes.data)
                if row[1]:continue
                assert row[0]==t
                api.sick_counts(lane.ptr,i-a,cnt.ctypes.data)
                api.earnings(lane.ptr,i-a,gold.ctypes.data)
                games[i].counters.append((t,int(row[13])-int(cnt[3]),int(row[11]),int(gold[1])))
            steer(lane,a,k)
        return tap
    def wave(self,games,w,learn):
        self.tapping=learn
        for g in games:
            if w==1:g.dataset=[]
            g.counters=[]
        steps=super().wave(games,w,learn)
        for g in games:
            v=g.log[-1]
            if not learn or not g.counters:continue
            x,cost,adjusted,action,wave,_=g.moves.pop()
            assert len(x)==(len(g.counters)+1)//2 and (wave==w).all()
            totals=torch.tensor(g.counters,dtype=torch.float32)
            assert torch.equal(totals[:,0],torch.arange((g.seed+w)%8,v['ticks'],8).float())
            end=torch.tensor([[v['ticks'],v['damage']-v['drain_hp'],v['kills'],v['collected']]])
            before=totals[::2]
            full=torch.cat([totals,end],0)
            after=full[(torch.arange(0,len(totals),2)+3).clamp_max(len(totals))]
            y=after-before
            assert (y>=0).all() and (y[:,0]<=24).all()
            # Censor short nonterminal tails; death is an observed outcome.
            use=(y[:,0]==24)|(v['status']==1)
            if use.any():g.dataset.append([x[use],cost[use],action[use],y[use,1:]])
        return steps

def arrays(games):
    combat=[];menus=[]
    for g in games:
        combat.extend(g.dataset)
        assert not g.moves
        if not g.trades:continue
        x,mask,y,w,prev=r.pack(g.trades)
        assert not mask.gather(1,y[:,None]).any()
        survived=torch.tensor([g.log[int(i)]['status']!=1 for i in w]).float()
        menus.append([x,mask,y,survived,prev])
    return [[torch.cat(ts).cuda() for ts in zip(*group)] for group in (combat,menus)]
