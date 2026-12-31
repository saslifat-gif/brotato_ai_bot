"""Single frozen shared Transformer plus optional shared action-value/economy heads."""
from compile import D,T,ROOT,sha,pins
import sys
sys.path.insert(0,str(ROOT/'flint_items/sensors/cadence51'))
import motion_model as c
import market as m, gear, native, runner as r, prior
from volume_model import context,tx,torch,np,history,SCALES
from torch import nn
from torch.nn import functional as F
SOURCE=ROOT/'runs/flint-cadence10-91210001/batch-02'
BASE='df2b3eea12e83f5922d3635035888b5a27df6da1ae579927619545c5df712af3'
def load():
    assert r.read(ROOT/'runs/flint-cadence-validation-91310001/selected.json')['selected']['hash']==sha(SOURCE/'joint.pt')==BASE
    net=c.make(c.training_stats(),SOURCE).cuda()
    assert net.forecast._fresh==net.forecast.versions()
    assert not any(p.requires_grad for p in net.parameters())
    return net

def features(rows,emb,z,short,raw,risk):
    # 24 public state features, including categorical trait -> one hot,
    # 6 directional sensors, 4 route features and frozen learned features.
    a=rows[:,1450:1474]
    cont=torch.cat([a[:,:21],a[:,22:]],1)
    trait=torch.arange(1,13,device=a.device)[None,:]==a[:,21:22]
    glob=torch.cat([cont.asinh(),trait.float(),rows[:,1370:1396].asinh()],1)
    local=torch.cat([rows[:,1396:1450].reshape(-1,9,6),rows[:,1474:].reshape(-1,9,4)],2)
    return torch.cat([emb,z,glob[:,None].expand(-1,9,-1),local.asinh(),
        torch.stack([short/12,raw,risk],-1)],2)

class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(146,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.value=nn.Linear(64,1)
        self.economy=nn.Linear(64,6)
        self.register_buffer('mu',torch.zeros(146))
        self.register_buffer('sd',torch.ones(146))
    def forward(self,f):
        z=self.stem((f-self.mu)/self.sd)
        return self.value(z).squeeze(-1),self.economy(z)

def infer(net,rows,details=False):
    core=rows[:,:1450];x,h,n=tx.inputs(core)
    e=net.shared(context(core))
    short=12*(net.movement(x,h)+net.shared.move(e).squeeze(-1)).sigmoid()
    draft=tx.live_refiner.proposal(core[:,1360:1370],short)
    z=net.forecast.predict(x,h,n,core[:,1370:])+.5*net.shared.future(e).tanh()
    raw=net.forecast.readout(z).squeeze(-1).sigmoid()
    local=x+.12*net.shared.refine(e).tanh().flatten(1)
    _,risk=net.refiner(z,draft,local,n,net.forecast.readout)
    refined=short+8*(risk-risk[:,:1])
    if details or hasattr(net,'extra'):
        f=features(rows,e,z,short,raw,risk)
        if details:return f
        a=net.extra(f)[0]
    else:a=torch.zeros_like(short)
    return torch.cat([short,short+8*(raw-raw[:,:1]),refined,a,a,a],1)

class GPU:
    def __init__(self,net,n):
        self.net=net
        self.x=torch.zeros(n,1510,pin_memory=True)
        self.rows=self.x.numpy()
        self.y=torch.empty(n,54,pin_memory=True)
        self.output=self.y.numpy()
        self.device=self.x.cuda()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):infer(net,self.device)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.device.copy_(self.x,non_blocking=True)
            self.pred=infer(net,self.device)
            self.y.copy_(self.pred,non_blocking=True)
    def step(self):
        self.graph.replay();torch.cuda.current_stream().synchronize()
