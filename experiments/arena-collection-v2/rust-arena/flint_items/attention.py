"""Frozen action/time Transformer and fixed cross-attention over past simulator examples.
No optimizer, JEPA weights, reward inputs, online updates, or game calls.
"""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import gather as g
from gather import D,digest,save,sw
import runner,small_net,live_refiner,world
import jepa_fit as data

OUT=D.parent/'runs/flint-attention-86610001'
BLUE=g.b.OUT/'training/batch-08/trained'
BASE=small_net.HERE/'temporal.pt'
MEMORY=4096
SEED=86610001

def inputs(x):
    return x[:,:216],x[:,216:1296].reshape(-1,5,216),x[:,1296:1360]

class RiskChannel(nn.Module):
    def forward(self,z):
        return z[...,:1]

class ActionForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=small_net.Temporal()
        self.readout=RiskChannel()
        self.register_buffer('keys',torch.zeros(32,MEMORY))
        self.register_buffer('bias',torch.zeros(MEMORY))
        self.register_buffer('values',torch.zeros(MEMORY,24))
        # Clockwise neighbours of each direction in the bridge convention.
        ring=[0,5,3,7,1,6,2,4]
        hood=torch.zeros(8,8)
        for i,j in enumerate(ring):
            hood[j,ring[i-1]]=hood[j,ring[(i+1)%8]]=.5
        self.register_buffer('hood',hood)
        self.register_buffer('idle',torch.eye(9)[:1])
    def query(self,x,h,n):
        logits=self.encoder(x,h)
        local=x.reshape(-1,9,6,4)
        # Rotate the 7 enemy/projectile time slices into the candidate's sector.
        sectors=n[:,:56].reshape(-1,7,8).transpose(1,2)
        peak=sectors.amax(1,keepdim=True)
        own=torch.cat((peak,sectors),1)
        flank=torch.cat((peak,self.hood@sectors),1)
        global_peak=peak.expand(-1,9,-1)
        density=sectors.mean(2,keepdim=True).mean(1,keepdim=True).expand(-1,9,-1)
        speed=n[:,None,62:63].expand(-1,9,-1)
        return torch.cat((logits.clamp(-8,6).unsqueeze(-1)*.38,
            logits.sigmoid().unsqueeze(-1)*2,self.idle.expand_as(logits).unsqueeze(-1)*2,
            local.amax(2)*2,local[:,:,-1,2:3]*2,speed,density*3,
            local[:,:,0,2:3],own*3,flank*1.5,global_peak),-1)
    @torch.no_grad()
    def populate(self,x,y,actions):
        # Fixed support set: one uniformly sampled direction per archived training
        # state. No labels, outcomes or reward are used to select examples.
        ix=torch.arange(len(x))
        q=self.query(*inputs(x))[ix,actions]
        v=y[ix,actions]
        self.keys.copy_(q.T)
        self.bias.copy_(-.5*q.square().sum(1))
        # Binary one-second hit, 2 x 11 bounded trajectory descriptors, half-second hit.
        self.values.copy_(torch.cat(((v[:,3,10:11]>0).float(),
            v[:,[1,3]][:,:,[0,1,2,3,4,5,6,7,8,9,11]].flatten(1),
            (v[:,1,10:11]>0).float()),1))
    def predict(self,x,h,near):
        q=self.query(x,h,near).reshape(-1,32)
        # Softmax of negative squared distance (query norm cancels).
        a=torch.addmm(self.bias,q,self.keys).softmax(-1)
        v=(a@self.values).reshape(-1,9,24)
        return torch.cat((torch.logit(v[:,:,:1],eps=.0001),v[:,:,1:]),2)
    def forward(self,x,h,near):
        return self.readout(self.predict(x,h,near)).squeeze(-1).sigmoid()

def verified(net,path,sha):
    if digest(path)!=sha:raise ValueError('Pin mismatch: '+str(path))
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    return net.eval().requires_grad_(False)

def build():
    assert digest(BASE)=='f63527738203254c9a928e67ec48f0d9b993f3ad808131dc448336a1d0774faa'
    net=ActionForecast().eval().requires_grad_(False)
    verified(net.encoder,BASE,digest(BASE))
    s,x,y=data.load()
    pool=(s<data.HOLD).nonzero().flatten()
    rng=torch.Generator().manual_seed(86600001)
    ix=pool[torch.randperm(len(pool),generator=rng)[:MEMORY]]
    actions=torch.randint(9,(MEMORY,),generator=rng)
    assert set(s[ix].tolist())<=set(range(data.TRAIN,data.TRAIN+data.NTRAIN))
    net.populate(x[ix],y[ix],actions)
    assert torch.isfinite(net.keys).all() and 0<net.values[:,0].mean()<1
    target=OUT/'transformer.pt'
    torch.save(net.state_dict(),target)
    hashes=sw.read(g.OUT/'results.json')['hashes']
    assert hashes==sw.read(BLUE/'trained.json')['hashes']
    candidate={k:v for k,v in hashes.items() if k!='jepa.pt'}
    candidate[target.name]=digest(target)
    save(OUT/'manifest.json',dict(baseline=hashes,candidate=candidate,source=digest(Path(__file__)),
        pretrained=digest(BASE),archive=digest(data.OUT/'targets.npz'),support_rows=ix.tolist(),
        actions=actions.tolist(),seeds=sorted(set(s[ix].tolist())),optimizer_updates=0,
        held_out=[data.HOLD,data.HOLD+data.NHOLD-1],fallback=False))
    return x[s>=data.HOLD],y[s>=data.HOLD]

def load_policy(transformer=True):
    manifest=sw.read(OUT/'manifest.json')
    assert manifest['source']==digest(Path(__file__))
    pins=manifest['candidate' if transformer else 'baseline']
    def get(model,k):return verified(model,BLUE/k,pins[k])
    forecast=(verified(ActionForecast(),OUT/'transformer.pt',pins['transformer.pt'])
              if transformer else get(world.World(),'jepa.pt'))
    parts=dict(temporal=get(small_net.Temporal(),'temporal.pt'),forecast=forecast,
               refiner=get(live_refiner.Refiner(),'refiner.pt'),
               shop=get(runner.shop.ShopTransformer(),'wr-shop.pt'))
    counts={k:sum(p.numel() for p in v.parameters()) for k,v in parts.items()}
    assert sum(counts.values())-counts['shop']<=1536521 and counts['shop']<=1000000
    # jepa is the old batch ABI field name; the candidate never constructs World.
    model=SimpleNamespace(model=parts['temporal'],jepa=forecast,refiner=parts['refiner'])
    return model,parts['shop'],parts

@torch.no_grad()
def evaluate(x,y,variant):
    m,_,parts=load_policy(variant)
    net=m.jepa
    counts={k:sum(p.numel() for p in v.parameters()) for k,v in parts.items()}
    example=net(*inputs(x[:10]))
    import time
    times=[]
    for i in range(120):
        start=time.perf_counter()
        net(*inputs(x[i:i+1]))
        times.append(1000*(time.perf_counter()-start))
    net.cuda()
    p=torch.cat([net(*inputs(q.cuda())).cpu() for q in x.split(192)])
    assert p.shape==(len(x),9) and torch.isfinite(p).all()
    assert torch.allclose(example,p[:10],atol=1e-4,rtol=1e-4)
    target=(y[:,:,3,10]>0).float()
    mixed=target.amax(1)>target.amin(1)
    choice=p.argmin(1)
    return dict(parameters=counts,states=len(p),branches=target.numel(),
        cpu_single_p95_ms=sorted(times[10:])[104],brier=(p-target).square().mean().item(),
        logloss=nn.functional.binary_cross_entropy(p,target).item(),mean_risk=p.mean().item(),
        hit_rate=target.mean().item(),mixed=int(mixed.sum()),
        avoidable_hit_rate=target[torch.arange(len(p)),choice][mixed].mean().item(),
        min_risk_move_damage=y[torch.arange(len(p)),choice,3,10].mean().item())

if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    print('FROZEN | JEPA vs Transformer | archived training support only | no updates')
    x,y=build()
    results={}
    for v,k in enumerate(('jepa','transformer')):
        results[k]=evaluate(x,y,v)
        print(k,results[k])
    save(OUT/'simulated.json',results)
