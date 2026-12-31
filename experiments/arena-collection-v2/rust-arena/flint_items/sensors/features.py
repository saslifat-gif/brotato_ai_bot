"""Sensor v2: frozen calibration, memory refresh, and smooth shop inputs."""
from engine import *
from torch import nn

Q=32+4+len(FIELDS)+len(DIRECTION)
MEM=tx.MEMORY
def load_data():
    meta=sw.read(OUT/'collection.json')
    assert meta['dll']==digest(DLL) and meta['frozen']==p.PINS
    assert all(digest(HERE/k)==v for k,v in meta['source'].items())
    assert meta['archive']==digest(OUT/'calibration.npz')
    with np.load(OUT/'calibration.npz') as archive:
        assert set(archive['seed'])==set(range(START,START+64))
        return tuple(torch.from_numpy(archive[k]) for k in ('x','y','shop'))

class Forecast(tx.ActionForecast):
    context_version=2
    def __init__(self):
        super().__init__()
        self.keys=torch.empty(Q,MEM)
        self.register_buffer('center',torch.zeros(Q))
        self.register_buffer('scale',torch.ones(Q))
        self.register_buffer('gain',torch.tensor([.72,.72,.65]+[.50]*29+
            [.18]*4+[.40,.18,.22,.22,.20,.42,.18,.22,.17,.26,.30,.20,.14,.15,.12,.22,.22,.15,.28,.20,.25,.10,.14,.16,.24,.20]+
            [.70,.42,.78,.15,.20,.18]))
        self._fresh=False
    def raw_query(self,x,h,n,ctx):
        base=super().query(x,h,n)
        global_fields=torch.cat([n[:,56:60],ctx[:,:26]],-1)
        return torch.cat((base,global_fields[:,None].expand(-1,9,-1),
                          ctx[:,26:].reshape(-1,9,6)),-1)
    def query(self,x,h,n,ctx):
        # Robust tails, finite gradients, no truncation at training maxima.
        z=(self.raw_query(x,h,n,ctx)-self.center)/self.scale
        return self.gain*(2*torch.asinh(z*.5))
    @torch.no_grad()
    def calibrate(self,rows):
        features=torch.cat([self.raw_query(*tx.inputs(b),b[:,1370:]) for b in rows.split(256)])
        self.center.copy_(features.mean((0,1)))
        # Do not amplify a rare one-hot flag, an unseen warning, or constant field.
        floor=torch.tensor([.15]*36+
            [.10,5,2,.10,.05,.10,1,4,12,.10,.15,15,2,6,20,60,60,5,1,10,2,3,1,1,1,4]+
            [1,.3,.15,.2,.2,.2],device=rows.device)
        self.scale.copy_(torch.maximum(features.std((0,1)),floor))
    def versions(self):
        return tuple(p._version for p in (*self.encoder.parameters(),self.center,self.scale,self.gain))
    @torch.no_grad()
    def refresh(self,rows,actions):
        if rows.shape!=(MEM,FULL) or actions.shape!=(MEM,):raise ValueError('invalid support dimensions')
        was=self.encoder.training
        self.encoder.eval()
        keys=[]
        for b,a in zip(rows.split(256),actions.split(256)):
            q=self.query(*tx.inputs(b),b[:,1370:])
            keys.append(q[torch.arange(len(a),device=b.device),a])
        q=torch.cat(keys)
        assert torch.isfinite(q).all()
        self.keys.copy_(q.T);self.bias.copy_(-.5*q.square().sum(1))
        self.encoder.train(was)
        self._fresh=self.versions()
    @torch.no_grad()
    def populate_v2(self,rows,y,actions):
        t=y[torch.arange(MEM,device=y.device),actions]
        self.values.copy_(torch.cat(((t[:,3,10:11]>0).float(),
            t[:,[1,3]][:,:,[0,1,2,3,4,5,6,7,8,9,11]].flatten(1),
            (t[:,1,10:11]>0).float()),1))
        self.refresh(rows,actions)
    def _apply(self,fn,recurse=True):
        valid=self._fresh==self.versions()
        result=super()._apply(fn,recurse)
        if valid:self._fresh=self.versions()
        return result
    def bind_optimizer(self,optimizer,rollout=None):
        # Refresh from the pinned training examples after encoder updates,
        # preserving any captured inference clone's CUDA buffer addresses.
        x,_,_=load_data()
        idx,actions=support(len(x))
        rows=x[idx].to(self.keys.device)
        actions=actions.to(self.keys.device)
        def post(opt,args,kwargs):
            self.refresh(rows,actions)
            if rollout is not None:
                rollout.load_state_dict(self.state_dict(),strict=True)
                rollout._fresh=rollout.versions()
        return optimizer.register_step_post_hook(post)
    def predict(self,x,h,near,ctx):
        if self._fresh!=self.versions():
            raise RuntimeError('Stale Transformer memory: refresh before inference')
        q=self.query(x,h,near,ctx).reshape(-1,Q)
        v=(torch.addmm(self.bias,q,self.keys).softmax(-1)@self.values).view(-1,9,24)
        return torch.cat((torch.logit(v[:,:,:1],eps=.0001),v[:,:,1:]),2)
    def forward(self,x,h,n,ctx):
        return self.predict(x,h,n,ctx)[:,:,0].sigmoid()

class Shop(nn.Module):
    def __init__(self,base,scale):
        super().__init__()
        self.base=base
        self.register_buffer('scale',scale)
    def normalize(self,x):
        # Preserve the pretrained coordinates through +/-2, compress larger
        # magnitudes monotonically instead of clipping anything at +/-4.
        z=x/self.scale
        tail=(z.abs()-2).clamp_min(0)
        return z.sign()*(z.abs().clamp_max(2)+torch.log1p(tail))
    def forward(self,x,mask):
        z=self.base.input(self.normalize(x))
        for block in self.base.blocks:z=block(z,src_key_padding_mask=mask)
        return self.base.head(z).squeeze(-1).float().masked_fill(mask,-1e6)

def support(n):
    rng=torch.Generator().manual_seed(87500001)
    return torch.randperm(n,generator=rng)[:MEM],torch.randint(9,(MEM,),generator=rng)

def loader(shop):
    meta=sw.read(OUT/'package.json')
    assert meta['parent']==p.PINS and meta['dll']==digest(DLL) and meta['features']==digest(Path(__file__))
    assert meta['checkpoint']==digest(OUT/'forecast-v2.pt')
    state=torch.load(OUT/'forecast-v2.pt',map_location='cpu',weights_only=True)
    model=Forecast().eval().requires_grad_(False)
    model.load_state_dict(state['forecast'],strict=True)
    model._fresh=model.versions()
    return model,Shop(shop,state['shop_scale']).eval().requires_grad_(False)

@torch.no_grad()
def build():
    assert not (OUT/'forecast-v2.pt').exists()
    x,y,tokens=load_data()
    net=Forecast().eval().requires_grad_(False)
    net.encoder.load_state_dict(ft.reload(p.CK).encoder.state_dict(),strict=True)
    net.calibrate(x)
    ix,act=support(len(x))
    net.populate_v2(x[ix],y[ix],act)
    scale=tokens.square().mean(0).sqrt().clamp_min(1)
    assert torch.isfinite(scale).all()
    # Reconstruct keys independently in different minibatch sizes.
    q=torch.cat([net.query(*tx.inputs(b),b[:,1370:]) for b in x[ix].split(96)])
    drift=float((q[torch.arange(MEM),act]-net.keys.T).abs().max())
    assert drift<.0001 and torch.isfinite(net.values).all()
    torch.save(dict(forecast=net.state_dict(),shop_scale=scale),OUT/'forecast-v2.pt')
    save(OUT/'package.json',dict(parent=p.PINS,checkpoint=digest(OUT/'forecast-v2.pt'),
        features=digest(Path(__file__)),dll=digest(DLL),collection=digest(OUT/'collection.json'),
        calibration_seeds=[START,START+63],support=MEM,key_width=Q,max_rebuild_error=drift,
        optimizer_updates=0,fallback=False))
    print('Package ready | calibration states',len(x),'| shop rows',len(tokens),'| rebuilt',MEM,'| max drift',drift)
    print('Nonzero sensors:',dict(zip(FIELDS,(x[:,1370:1396]!=0).sum(0).tolist())))
if __name__=='__main__':build()
