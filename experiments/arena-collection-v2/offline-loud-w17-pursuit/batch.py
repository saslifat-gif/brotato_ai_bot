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
    def __init__(self,m,n):
        self.host=torch.zeros((n,WIDTH),pin_memory=True)
        self.output=torch.empty((n,9),pin_memory=True)
        self.input=torch.zeros_like(self.host,device='cuda')
        s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):out=cost(m,self.input)
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):
            self.out=cost(m,self.input)
        self.array=self.host.numpy()
        self.raw=self.output.numpy()
    def infer(self):
        self.input.copy_(self.host,non_blocking=True)
        self.graph.replay()
        self.output.copy_(self.out)

class Batch:
    def __init__(self,n,workers,updated=False):
        assert 1<=n<=128 and 1<=workers<=min(n,16)
        assert torch.cuda.is_available() and len(AGES)==5 and max(AGES)<=24
        assert all(r.digest(r.CODE/'common_arena'/k)==v for k,v in r.read(r.CODE/'source.json').items())
        self.n=n;self.workers=workers
        self.model,self.shop,parts=r.policies(updated)
        for m in parts.values():m.eval().cuda().requires_grad_(False)
        self.gpu=GPU(self.model,n)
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
            if t in (0,100) and w in (1,11,14,20):
                check=cost(self.model,self.gpu.input[:1]).cpu().numpy()
                delta=float(np.max(abs(check-self.gpu.raw[:1])))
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
                    v[:,1370:1379],v[:,1379:1388],v[:,1388].long(),torch.full_like(ts,w),ts,v[:,1390],v[:,1391]]
        return rows,samples
    def menus(self,games,training,gens,trades):
        pending=[g for g in games if g.phase not in ('done','combat')]
        while pending:
            feats=np.zeros((len(pending),6,r.shop.WIDTH),'f')
            masks=np.ones((len(pending),6),bool)
            ids=[]
            for i,g in enumerate(pending):
                indices,x=r.offers(g.menu);ids.append(indices)
                feats[i,:len(x)]=x;masks[i,:len(x)]=False
            ft=torch.from_numpy(feats);mask=torch.from_numpy(masks)
            out=self.shop(ft.cuda(),mask.cuda()).cpu()
            assert torch.isfinite(out).all()
            for i,g in enumerate(pending):
                a=int(torch.multinomial((out[i]/.85).softmax(0),1,generator=gens[g.seed])) if training else int(out[i].argmax())
                if training and len(ids[i])>1:trades[g.seed].append((ft[i].clone(),mask[i].clone(),a,out[i].clone(),g.battle.wave))
                assert g.step(ids[i][a])==0.
            pending=[g for g in pending if g.phase not in ('combat','done')]
