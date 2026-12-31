"""Batched, offline Well-Rounded SMG inference for common_campaign_v1.1."""
import time,sys,argparse,math,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from native import Lanes,WIDTH,AGES,native,finish_wave,np,r
from runner import torch,live_refiner
clock=time.perf_counter
def cost(m,rows):
    x=rows[:,:216];h=rows[:,216:1296].view(-1,5,216)
    near=rows[:,1296:1360];base=rows[:,1360:]
    short=12*m.model(x,h).sigmoid()
    draft=live_refiner.proposal(base,short)
    z=m.jepa.predict(x,h,near)
    _,risk=m.refiner(z,draft,x,near,m.jepa.readout)
    return short+8*(risk-risk[:,:1])

class GPU:
    def __init__(self,models,per):
        self.names=list(models)
        n=len(models)*per
        self.per=per
        self.array=np.zeros((n,WIDTH),'f')
        self.raw=np.zeros((n,9),'f')
        def forward(rows):
            return torch.cat([cost(m,x) for m,x in zip(models.values(),rows.split(per))],0)
        self.host=torch.zeros((n,WIDTH),pin_memory=True)
        self.output=torch.empty((n,9),pin_memory=True)
        self.input=torch.zeros_like(self.host,device='cuda')
        s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):out=forward(self.input)
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):
            self.out=forward(self.input)
    def assign(self,games):
        counts={k:0 for k in self.names};offset=[]
        for g in games:
            assert counts[g.kind]<self.per
            offset.append(self.names.index(g.kind)*self.per+counts[g.kind]);counts[g.kind]+=1
        self.idx=np.array(offset);self.n=len(games)
        self.host.zero_()
    def infer(self):
        self.host.numpy()[self.idx]=self.array[:self.n]
        self.input.copy_(self.host,non_blocking=True)
        self.graph.replay()
        self.output.copy_(self.out)
        self.raw[:self.n]=self.output.numpy()[self.idx]

class Batch:
    def __init__(self,n,workers,updated=False):
        assert 1<=n<=128 and 1<=workers<=min(n,16)
        assert torch.cuda.is_available() and len(AGES)==5 and max(AGES)<=24
        assert all(r.digest(r.CODE/'common_arena'/k)==v for k,v in r.read(r.CODE/'source.json').items())
        self.n=n;self.workers=workers
        self.models={};self.shops={}
        for name,path in updated.items():
            r.D=path
            model,shop,parts=r.policies(True)
            for m in parts.values():m.eval().cuda().requires_grad_(False)
            self.models[name]=model;self.shops[name]=shop
        self.gpu=GPU(self.models,n//len(updated))
        self.lanes=[Lanes(math.ceil(n/workers),i) for i in range(workers)]
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.sizes=[];self.timing=np.zeros(4);self.override=0
        self.max_delta=0
    def close(self):
        self.pool.shutdown()
        for lane in self.lanes:lane.close()
    def dispatch(self,f):
        if len(self.blocks)==1:f(self.blocks[0])
        else:
            for done in self.pool.map(f,self.blocks):pass
    def combat(self,games,w,training=False,limit=0):
        n=len(games);assert 0<n<=self.n and all(g.battle.wave==w and g.phase=='combat' for g in games)
        bounds=np.linspace(0,n,min(n,self.workers)+1,dtype=int).tolist()
        self.blocks=[(self.lanes[j],a,b-a) for j,(a,b) in enumerate(zip(bounds,bounds[1:]))]
        for lane,a,k in self.blocks:
            for i in range(k):lane.start(i,games[a+i].battle)
        ticks=round(games[0].battle.state['wave']['duration']*24)
        if limit:ticks=min(limit,ticks)
        # Independent draws follow torch.multinomial's exponential race. Use
        # per-wave per-seed generators, independent of lane assignment and deaths.
        draws=torch.empty((n,ticks,9))
        for i,g in enumerate(games):
            gen=torch.Generator().manual_seed(g.seed*23+w)
            # A single (ticks,9) call changes PyTorch's generator advancement.
            # Keep one 9-way exponential draw per call like the scalar sampler.
            for draw in draws[i].unbind():draw.exponential_(generator=gen)
        draws=draws.transpose(0,1).contiguous().numpy()
        assert np.all(draws>0)
        self.gpu.assign(games)
        obs=self.gpu.array;obs.fill(0)
        past=np.empty((24,n,216),'f')
        status=np.zeros(n,np.int32)
        rec=np.zeros((n,4),'f')
        adj=np.empty((n,9),'f')
        samples=[[] for g in games]
        if training:
            slots=[np.array([i for i,g in enumerate(games) if (w+g.seed)%8==j],dtype=int) for j in range(8)]
            buffer=np.empty((ticks//8+1,n,WIDTH+9+9+4),'f')
        def observe(block):
            lane,a,k=block
            native.observe(lane.ptr,k,obs.ctypes.data+4*a*WIDTH)
        guide=self.guide(games,w,obs,adj) if hasattr(self,"guide") else None
        planner=self.planner(games,w) if hasattr(self,'planner') else None
        chosen=np.zeros(n,dtype=np.int32)
        def step(block):
            lane,a,k=block
            if guide: guide(lane,a,k)
            force=None
            if planner:
                force=chosen.ctypes.data+4*a
                planner(lane,a,k,adj.ctypes.data+36*a,draws.ctypes.data+36*(t*n+a),rec.ctypes.data+16*a,force)
            err=native.tick(lane.ptr,k,adj.ctypes.data+36*a,draws.ctypes.data+36*(t*n+a),
                            rec.ctypes.data+16*a,status.ctypes.data+4*a,force)
            if err:raise RuntimeError(('combat',err,w,t,a,k))
        history=obs[:n,216:1296].reshape(n,5,216)
        start=clock()
        for t in range(ticks):
            self.dispatch(observe)
            if t:
                for j,age in enumerate(AGES):history[:,j]=past[max(0,t-age)%24]
            else:history[:]=obs[:n,None,:216]
            past[t%24]=obs[:n,:216]
            t1=clock()
            self.gpu.infer()
            if t==0 and w in (1,11,20):
                seen=set()
                for row,g in enumerate(games):
                    if g.kind in seen:continue
                    seen.add(g.kind)
                    idx=self.gpu.idx[row]
                    check=cost(self.models[g.kind],self.gpu.input[idx:idx+1]).cpu().numpy()
                    delta=float(np.max(abs(check-self.gpu.raw[row:row+1])))
                    assert delta<.003,delta
                    self.max_delta=max(self.max_delta,delta)
            adj[:]=self.gpu.raw[:n]
            t2=clock()
            active=status==0
            self.dispatch(step)
            t3=clock()
            self.override+=int(np.count_nonzero(active & (rec[:,0]!=rec[:,1])))
            self.sizes.append(int(active.sum()))
            if training:
                sl=slots[t%8];j=sl[active[sl]]
                buf=buffer[t//8]
                buf[j,:WIDTH]=obs[j];buf[j,WIDTH:WIDTH+9]=self.gpu.raw[j]
                buf[j,WIDTH+9:WIDTH+18]=adj[j];buf[j,WIDTH+18:]=rec[j]
            now=clock()
            self.timing+=(t1-start,t2-t1,t3-t2,now-t3)
            start=now
            if status.all():break
        if not limit and not status.all():raise RuntimeError(('unresolved wave',w,status))
        rows=[lane.result(i) for lane,a,k in self.blocks for i in range(k)]
        if training:
            for i,g in enumerate(games):
                offset=(w+g.seed)%8
                ts=torch.arange(offset,max(offset,int(rows[i]['ticks'])),8)
                if not len(ts):continue
                v=torch.from_numpy(buffer[:len(ts),i].copy())
                samples[i]=[v[:,:216],v[:,216:1296].view(-1,5,216),v[:,1296:1360],v[:,1360:1370],
                    v[:,1370:1379],v[:,1379:1388],v[:,1389].long(),torch.full_like(ts,w),ts,v[:,1390],v[:,1391]]
        return rows,samples
