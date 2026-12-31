"""Shared action-conditioned combat state and previous-wave shopping context."""
import sys
from pathlib import Path
VOL=Path(__file__).resolve().parent
sys.path.insert(0,str(VOL.parent))
import engine as sensors
import policy_only as policy
from policy_only import PolicyBatch,PolicyWorker,POLICY,report
from features import *
import copy,math
from torch.nn import functional as F
from statistics import mean

# Identical FP32 attention kernels for CUDA-graph rollout and gradient replay.
torch.backends.mha.set_fastpath_enabled(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)

TRAIN,VAL,TEST,SMOKE=88810001,88910001,89010001,89110001
RUN=ROOT/'runs/flint-volume10-88810001'
VALID=ROOT/'runs/flint-volume-validation-88910001'
ORIG=ROOT/'runs/flint-joint-only-88410001'
CAL=ROOT/'runs/flint-volume-support-89210001'
VLIB=ROOT/'target/volume8881/volumes.dll'
api=ct.CDLL(str(VLIB))
for key in ('observe_plus','steer_plus','labels','describe_live','revise_live','plan_plus'):
    src=getattr(sensors.lib,key)
    dest=getattr(api,key);dest.argtypes=src.argtypes;dest.restype=src.restype
api.set_shapes.argtypes=[P,I,P,I,ct.c_double];api.set_shapes.restype=I
names=list(sw.read(VOL/'geometry.json')['data']['enemies'])
assert api.volume_tests(*map(names.index,['charger','bruiser','baby_alien']))==0
class VolumeWorker(PolicyWorker):
    def start(self,i,b):
        super().start(i,b)
        ids=np.asarray([names.index(s[1]['id']) for s in b.spawns],np.uint8)
        rc=api.set_shapes(self.ptr,i,ids.ctypes.data,len(ids),b.stats['pickup_range'])
        if rc:raise RuntimeError(('set_shapes',rc,b.wave))

HISTORY='damage hp_recovered kills income pickups boxes fruit minimum_hp end_hp near_deaths seconds_below_20pct kill_fraction duration'.split()
SCALES=np.array([20,20,150,150,120,2,4,1,1,2,5,1,60],dtype='f')
assert len(SCALES)==len(HISTORY)
GROUPS=('shared','movement','forecast','refiner','shop')
RATES=(.00012,.000002,.000012,.000004,.000008)
def context(x):
    return torch.cat((x[:,1296:1360],x[:,1370:]),1)

class Shared(nn.Module):
    def __init__(self,stats):
        super().__init__()
        self.register_buffer('mu',stats[0].clone())
        self.register_buffer('scale',stats[1].clone())
        self.global_net=nn.Sequential(nn.Linear(90,96),nn.SiLU(),nn.Linear(96,64))
        self.joint=nn.Sequential(nn.Linear(70,64),nn.SiLU(),nn.Linear(64,48),nn.LayerNorm(48))
        self.move=nn.Linear(48,1)
        self.future=nn.Linear(48,24)
        self.refine=nn.Linear(48,24)
        for z in (self.move,self.future,self.refine):
            nn.init.normal_(z.weight,std=.003);nn.init.zeros_(z.bias)
    def forward(self,ctx):
        z=torch.asinh((ctx-self.mu)/self.scale)
        global_z=self.global_net(z[:,:90])[:,None].expand(-1,9,-1)
        return self.joint(torch.cat((global_z,z[:,90:].reshape(-1,9,6)),2))

class HistoryShop(nn.Module):
    def __init__(self,shop):
        super().__init__()
        self.net=shop
        self.history=nn.Sequential(nn.Linear(48+len(HISTORY),64),nn.SiLU(),nn.Linear(64,224))
        nn.init.normal_(self.history[-1].weight,std=.005);nn.init.zeros_(self.history[-1].bias)
    def forward(self,x,mask,summary,combat):
        b=self.net.base
        z=b.input(self.net.normalize(x))
        # Candidate-dependent modulation, not a constant added to every score.
        gain,bias=self.history(torch.cat([combat.mean(1),summary],1)).chunk(2,-1)
        z=z*(1+.3*gain[:,None].tanh())+bias[:,None]
        for block in b.blocks:z=block(z,src_key_padding_mask=mask)
        return b.head(z).squeeze(-1).masked_fill(mask,-1e6)

def training_stats():
    x,_,_=load_data()
    c=context(x)
    floor=torch.tensor([.12]*64+[.1,4,2,.1,.05,.1,1,4,10,.1,.15,15,2,6,20,60,60,5,1,10,2,3,1,1,1,4]+[1,.3,.15,.2,.2,.2]*9)
    return c.mean(0),torch.maximum(c.std(0),floor)

class Joint(nn.Module):
    def __init__(self,base,forecast,shop,stats):
        super().__init__()
        self.shared=Shared(stats)
        self.movement=base.model
        self.forecast=forecast
        self.refiner=base.refiner
        self.shop=HistoryShop(shop)
    def combat(self,rows):
        x,h,n=tx.inputs(rows)
        embedding=self.shared(context(rows))
        short=12*(self.movement(x,h)+self.shared.move(embedding).squeeze(-1)).sigmoid()
        draft=tx.live_refiner.proposal(rows[:,1360:1370],short)
        # Post-retrieval residual: the stored key coordinates depend only on
        # the forecast encoder. The optimizer hook refreshes them every step.
        z=self.forecast.predict(x,h,n,rows[:,1370:])+.5*self.shared.future(embedding).tanh()
        local=x+.12*self.shared.refine(embedding).tanh().flatten(1)
        _,risk=self.refiner(z,draft,local,n,self.forecast.readout)
        return short+8*(risk-risk[:,:1]),z[:,:,0],risk
    def offer(self,x,mask,prior):
        return self.shop(x,mask,prior[:,144:],self.shared(prior[:,:144]))
    def counts(self):
        counts={k:sum(q.numel() for q in getattr(self,k).parameters()) for k in GROUPS}
        assert sum(counts.values())-counts['shop']<=1536521 and counts['shop']<=1000000
        return counts

def make(stats,checkpoint=None):
    base,wr,_=tx.load_policy(True)
    forecast,shop=loader(wr)
    net=Joint(base,forecast,shop,stats)
    if not checkpoint:
        assert sw.read(ORIG/'manifest.json')['initial']==digest(ORIG/'initial.pt')
        net.load_state_dict(torch.load(ORIG/'initial.pt',map_location='cpu',weights_only=True),strict=True)
        net.forecast._fresh=net.forecast.versions()
    if checkpoint:
        info=sw.read(checkpoint/'checkpoint.json')
        assert info['hash']==digest(checkpoint/'joint.pt')
        net.load_state_dict(torch.load(checkpoint/'joint.pt',map_location='cpu',weights_only=True),strict=True)
        net.forecast._fresh=net.forecast.versions()
    net.counts()
    return net.eval().requires_grad_(False)

def history(row,hp,start):
    hp=np.r_[hp,row['hp']/max(1,row['maxhp'])]
    near=hp<=.20
    # Net actual health restored includes level-up healing; no overheal.
    recovered=max(0,row['damage']+row['hp']-start)
    v=[row['damage'],recovered,row['kills'],row['income'],row['materials'],row['boxes'],row['fruits'],
       hp.min(),hp[-1],int(near[0])+int((near[1:]&~near[:-1]).sum()),float(near[:-1].sum()/24),
       row['kills']/max(1,row['spawned']),row['ticks']/24]
    return np.asarray(v,dtype='f')

class Controller(PolicyBatch):
    def combat(self,games,w,**kwargs):
        n=len(games)
        self.hp=np.zeros((2161,n),'f')
        self.avg=np.zeros((n,144),'d')
        start=[x.battle.player['health'] for x in games]
        rows,z=super().combat(games,w,**kwargs)
        for i,(game,q) in enumerate(zip(games,rows)):
            ticks=int(q['ticks'])
            h=history(q,self.hp[:ticks,i],start[i])
            game.prior=np.concatenate([self.avg[i]/ticks,np.arcsinh(h/SCALES)]).astype('f')
            game.prior_wave=w
            game.routes[-1]['history']=dict(zip(HISTORY,map(float,h)))
            assert 0<=h[7]<=1.0001 and np.isfinite(game.prior).all()
        return rows,z
    def planner(self,games,w):
        original=super().planner(games,w)
        clocks={a:0 for lane,a,k in self.blocks}
        ids=np.array([x.index for x in games],dtype='i')
        obs=self.gpu.array
        buckets={a:[] for _,a,k in self.blocks}
        if self.learn:self.records.append(buckets)
        valid=np.zeros(len(games),np.int32)
        future=np.empty((len(games),9,4,12),'f')
        def decide(lane,a,k,adj,draw,rec,force):
            t=clocks[a];clocks[a]+=1
            b=slice(a,a+k)
            self.hp[t,b]=obs[b,1370]
            # observe_plus zeroes inactive lanes. Never include another wave.
            self.avg[b,:64]+=obs[b,1296:1360]
            self.avg[b,64:]+=obs[b,1370:]
            if self.learn:
                err=api.labels(lane.ptr,k,a+11*w,48,valid.ctypes.data+4*a,future.ctypes.data+4*432*a)
                if err:raise RuntimeError(('labels',err))
            original(lane,a,k,adj,draw,rec,force)
            if self.learn:
                j=valid[b].nonzero()[0]
                if len(j):
                    z=j+a
                    fixed=np.ctypeslib.as_array((ct.c_float*(9*k)).from_address(adj)).reshape(k,9)
                    actions=np.ctypeslib.as_array((ct.c_int*k).from_address(force))
                    buckets[a].append((obs[z],(future[z] if self.calibrating else future[z,:,3,10]).copy(),self.gpu.raw[z],
                        fixed[j],actions[j],ids[z]))
        return decide

@contextmanager
def session(network,learn=True,calibrating=False):
    # Only the identity policy callback runs in the arena.
    def factory(updated):
        assert updated and runner.D==p.CK
        return network,network.shop,{'joint':network}
    class Batch(Controller):
        def __init__(self,*args):
            with patch.object(runner,'policies',factory):
                super().__init__(*args)
    def inference(net,x):return net.combat(x)[0]
    with patch.object(sensors,'lib',api),patch.object(policy,'lib',api),\
         patch.object(p,'Worker',VolumeWorker),patch.object(sensors,'Engine',Batch),\
         patch.object(sensors,'inference',inference),sensors.session(128,loader) as e:
        assert len({lane.live._handle for lane in e.lanes})==6
        assert all(isinstance(lane,VolumeWorker) for lane in e.lanes)
        assert m.lib is m.native.native is m.batch.native is api
        e.calibrating=calibrating
        e.learn=learn;e.shop_samples=[];e.menu_calls=0
        assert e.models['loud'] is network
        with patch.object(g.f.r,'menus',menus):yield e

@torch.no_grad()
def menus(engine,games):
    pending=[x for x in games if x.phase not in ('done','combat')]
    while pending:
        x=np.zeros((len(pending),6,100),'f')
        mask=np.ones((len(pending),6),bool)
        options=[]
        for i,game in enumerate(pending):
            assert game.prior_wave==game.menu.wave
            ids,tokens=runner.offers(game.menu)
            x[i,:len(ids)]=tokens;mask[i,:len(ids)]=False
            options.append(ids)
        summary=np.stack([v.prior for v in pending])
        values=engine.models['loud'].offer(*[torch.from_numpy(v).cuda() for v in (x,mask,summary)]).cpu().numpy()
        assert np.isfinite(values).all()
        engine.menu_calls+=len(pending)
        for i,game in enumerate(pending):
            menu=game.menu;ids=options[i];logits=values[i]
            if game.build_style!='original' and menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
                ids=ids+[4];logits[len(ids)-1]=0
            choice=g.f.tune.rank(menu,ids,logits,game.build_style)
            if engine.learn and choice in options[i] and len(options[i])>1:
                engine.shop_samples.append((x[i].copy(),mask[i].copy(),summary[i].copy(),options[i].index(choice),game.index))
            assert game.step(choice)==0
        pending=[x for x in pending if x.phase not in ('combat','done')]

def games(ids):
    out=[]
    for i,seed in enumerate(ids):
        v=g.campaign(seed);v.index=i
        out.append(v)
    return out
