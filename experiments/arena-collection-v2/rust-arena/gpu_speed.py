"""Paired wave-17 rollout timings. Frozen FP32 policy; no training or bridge."""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import run
from arena import HERE, Wave, lib, opening, read
from cpu_workers import Parallel, planners, worker_pool

torch = run.torch
move = run.loud_move
P = ct.c_void_p
batch = lib.arena_batch17
batch.argtypes = [P, P, ct.c_size_t, P, P, P, P]
batch.restype = ct.c_int


class Controller(ct.Structure):
    _fields_ = [(k, P) for k in ('observe','guide','pressure','choose','dirs','style')] + [
        ('reach',ct.c_double), ('horde',ct.c_int)]

    def __init__(self, m, env):
        super().__init__(ct.cast(m.lib.observe_live,P), ct.cast(m.live.guide,P),
                         ct.cast(m.lib.pressure,P), ct.cast(m.lib.choose_live,P),
                         m.dirs.ctypes.data, m.styles[env.w].ctypes.data, env.reach, env.tag=='horde')
        self.owner = m


def cost(parts, rows):
    model, jepa, refiner = parts
    x = rows[:, :216]
    h = rows[:, 216:1296].view(-1,5,216)
    near = rows[:, 1296:1360]
    base = rows[:, 1360:]
    short = 12*model(x,h).sigmoid()
    draft = move.live_refiner.proposal(base,short)
    z = jepa.predict(x,h,near)
    _, risk = refiner(z,draft,x,near,jepa.readout)
    return short + 8*(risk-risk[:,:1])


class Engine:
    def __init__(self, parts, n, cuda, overlap=False):
        self.cuda = cuda
        self.groups = 2 if overlap else 1
        self.width = n // self.groups
        if overlap and (not cuda or n % 2):
            raise ValueError('Pipelining needs two equal CUDA groups')
        self.parts = parts
        self.host = torch.zeros((n,1370),pin_memory=cuda)
        self.out = torch.empty((n,9),pin_memory=cuda)
        self.rows = self.host.numpy()
        if cuda:
            self.device = self.host[:self.width].cuda()
            # The attention sequences are only 5 or 9 tokens. Ordinary
            # FP32 math avoids the high setup cost of tiled attention here.
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                self.capture(parts,n)
        self.predict()

    def capture(self,parts,n):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                cost(parts,self.device)
        torch.cuda.current_stream().wait_stream(stream)
        # Capture DMA as well as the network. Each half has fixed, pinned
        # input and output addresses. Graphs share the GPU input buffer
        # and must be replayed serially on the same stream.
        self.graphs = {}
        for lo in range(0,n,self.width):
            group = slice(lo,lo+self.width)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                self.device.copy_(self.host[group],non_blocking=True)
                self.out[group].copy_(cost(parts,self.device),non_blocking=True)
            self.graphs[lo] = graph

    def enqueue(self, group):
        self.graphs[group.start].replay()

    def predict(self):
        if self.cuda:
            for lo in range(0,len(self.host),self.width):
                self.enqueue(slice(lo,lo+self.width))
            torch.cuda.current_stream().synchronize()
        else:
            self.out.copy_(cost(self.parts,self.host))


def samples(seeds,wave=17,ticks=1440):
    # Match the scalar torch.multinomial CPU generator, one draw per step.
    draws = torch.empty((len(seeds),ticks,9))
    for i,seed in enumerate(seeds):
        gen = torch.Generator().manual_seed(seed*23+wave)
        for d in draws[i].unbind():
            d.exponential_(generator=gen)
    if not (draws>0).all():
        raise RuntimeError('Nonpositive race sample')
    return draws.transpose(0,1).contiguous().numpy()


def history(rows, hist, views, t, group):
    for j,age in enumerate(move.small_net.AGES):
        views[group,j] = hist[max(0,t-age)%24,group] if t else rows[group,:216]
    hist[t%24,group] = rows[group,:216]


def threaded(engine, envs, done, draws, owners):
    # Two independent halves alternate on the same CUDA stream. The previous
    # half's CPU transition fits inside the current half's inference. Never
    # issue two CPU dispatches together: each shard has one mutable planner.
    width = engine.width
    groups = [slice(i,i+width) for i in range(0,len(envs),width)]
    stream = torch.cuda.current_stream() if engine.cuda else None
    calls = steps = 0
    if tuple(move.small_net.AGES)!=(1,3,6,12,24):
        raise RuntimeError('Native lane history requires the approved time offsets')
    with worker_pool(len(owners)) as pool:
        blocks = [Parallel(Controller,owners,envs[g],engine,done,pool,g.start) for g in groups]
        active = [b.start() for b in blocks]

        def advance(i, noise):
            count, remaining = blocks[i].advance(noise)
            if count != active[i]:
                raise RuntimeError(('parallel count mismatch',count,active[i]))
            active[i] = remaining
            return count

        if engine.groups == 2:
            # Queue both halves before waiting for the first. Each event
            # protects its own pinned input and output slots. The next
            # inference can start as soon as its CPU step finishes.
            events = [torch.cuda.Event() for _ in groups]
            def submit(i):
                engine.enqueue(groups[i])
                events[i].record(stream)

            try:
                for i in range(2):
                    submit(i)
                    steps += 1
                for t,exp in enumerate(draws):
                    for i,g in enumerate(groups):
                        if active[i]:
                            events[i].synchronize()
                            calls += advance(i,exp[g])
                            if active[i] and t+1<len(draws):
                                submit(i)
                                steps += 1
                    if not any(active):
                        break
            finally:
                stream.synchronize()
        else:
            for exp in draws:
                engine.predict()
                steps += 1
                calls += advance(0,exp)
                if not active[0]:
                    break
    return calls,steps


def roll(m, engine, seeds, cfg, draws, audit=False, owners=None):
    start = perf_counter()
    n = len(seeds)
    done = np.zeros(n,'i')
    rows = engine.rows
    rows.fill(0)
    calls = steps = 0
    max_delta = 0.
    with ExitStack() as stack:
        envs = [stack.enter_context(Wave(s,17,**cfg)) for s in seeds]
        handles = (P*n)(*[e.ptr for e in envs])
        controller = Controller(m,envs[0])
        args = ct.byref(controller),handles,n,rows.ctypes.data
        if owners and len(owners)>1:
            calls,steps = threaded(engine,envs,done,draws,owners)
        else:
            hist = np.empty((24,n,216),'f')
            views = rows[:,216:1296].reshape(n,5,216)
            if engine.groups!=1:
                raise ValueError('Expected a single-group reference')
            for t,exp in enumerate(draws):
                active = batch(*args,None,None,done.ctypes.data)
                if active<=0:
                    raise RuntimeError(('observe',active))
                history(rows,hist,views,t,slice(None))
                engine.predict()
                if audit and t%96==0:
                    delta = (engine.out-cost(m.pursuit,engine.host)).abs().max().item()
                    if not 0<=delta<0.001:
                        raise RuntimeError(('Neural cost mismatch',delta))
                    max_delta = max(max_delta,delta)
                count = batch(*args,engine.out.data_ptr(),exp.ctypes.data,done.ctypes.data)
                if count!=active:
                    raise RuntimeError(('plan',active,count))
                calls += active
                steps += 1
                if done.all():
                    break
        records = [[e.seed,e.result()] for e in envs]
    elapsed = perf_counter()-start
    if not done.all() or calls!=sum(r['ticks'] for _,r in records):
        raise RuntimeError('Incomplete wave')
    sim = sum(r['elapsed'] for _,r in records)
    return dict(wall_s=elapsed,steps_per_s=calls/elapsed,aggregate_realtime=sim/elapsed,
                simulated_s=sim,movement_calls=calls,model_batches=steps,
                padded_rows=steps*engine.width-calls,shop_calls=0), records, max_delta


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sizes',type=int,nargs='+',default=[8,32,64])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--workers',type=int,default=1,help='Isolated CPU planner shards (1-16)')
    parser.add_argument('--pipeline',action='store_true',help='Overlap CUDA inference with CPU steps')
    parser.add_argument('--gpu-only',action='store_true',
                        help='Skip timed CPU rolls; retain the eight-seed reference and cost checks.')
    a = parser.parse_args()
    if a.output.exists() or not 1<=a.repeats<=7 or not all(8<=n<=256 for n in a.sizes):
        parser.error('Use new output, 1-7 repeats and 8-256 lanes')
    if not 1<=a.workers<=min(16,min(a.sizes)):
        parser.error('Use 1-16 workers, at most one per lane')
    if a.pipeline and (a.workers<2 or any(n%2 or n<2*a.workers for n in a.sizes)):
        parser.error('Pipeline needs 2+ workers and two equal groups with at least one lane per worker')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required: no fallback')
    # Match the CPU attention arithmetic rather than fused approximations.
    # Only disable the CUDA transformer fast path during graph capture.
    # The CPU reference keeps its usual inference settings.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference = read(HERE/'parallel-speed.json')
    cfg = opening(45,17)
    pins = run.check()
    profile = hashlib.sha256((HERE/'profile.json').read_bytes()).hexdigest()
    if pins!=reference['model'] or profile!=reference['calibration']:
        raise RuntimeError('Unmatched model or calibration')
    m = move.Movement()
    from copy import deepcopy
    gpu = tuple(deepcopy(part).cuda() for part in m.pursuit)
    if not all(p.is_cuda and p.dtype==torch.float32 for net in gpu for p in net.parameters()):
        raise RuntimeError('Expected FP32 GPU specialist')
    data = dict(model=pins,calibration=profile,device=torch.cuda.get_device_name(),
                torch=torch.__version__,cuda=torch.version.cuda,skill='pursuit-71241001',
                source='offline Rust CPU physics + MPC; wave 17 opening 045',
                training=False,fallback=False,workers=a.workers,pipeline=a.pipeline,
                attention='fp32-math',dispatch='rust-pool' if a.workers>1 else 'serial',
                arena_sha256=hashlib.sha256(Path(lib._name).read_bytes()).hexdigest(),results=[])
    print(data['device'],a.workers,'CPU workers',flush=True)
    with planners(m,pins,a.workers) as owners:
        measure(a,m,gpu,owners,reference,cfg,data)
    data['peak_allocated_MiB'] = max(r['peak_allocated_MiB'] for r in data['results'])
    with a.output.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def measure(a,m,gpu,owners,reference,cfg,data):
    for n in a.sizes:
        torch.cuda.reset_peak_memory_stats()
        seeds = list(range(75451001,75451001+n))
        if seeds[:8]!=reference['seeds']:
            raise RuntimeError('Wrong seed range')
        noise_start = perf_counter()
        draws = samples(seeds)
        noise_s = perf_counter()-noise_start
        engines = {} if a.gpu_only else {'cpu':Engine(m.pursuit,n,False)}
        fast = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            ref = Engine(gpu,n,True)
            engines['cuda'] = Engine(gpu,n,True,True) if a.pipeline else ref
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)
        # Untimed parity run. All timed runs also check final state equality.
        # The untimed reference uses the original single-planner loop.
        check, expected, delta = roll(m,ref,seeds,cfg,draws,True)
        matches = sum(x==y for x,y in zip(expected,reference['records']))
        print(n,'GPU vs scalar CPU exact final rows',matches,'/8, cost delta',delta,flush=True)
        if matches!=8:
            for x,y in zip(expected,reference['records']):
                if x!=y:
                    print(x,y)
                    break
            raise RuntimeError('Scalar parity failed')
        times = {name:[] for name in engines}
        for k in range(a.repeats):
            order = list(engines) if k%2==0 else list(reversed(engines))
            for name in order:
                stats,records,_ = roll(m,engines[name],seeds,cfg,draws,owners=owners)
                if records!=expected:
                    raise RuntimeError((n,name,'CPU/GPU or repeat mismatch'))
                times[name].append(stats)
                print(n,name,round(stats['wall_s'],3),round(stats['steps_per_s']),flush=True)
        rates = {name:median(x['steps_per_s'] for x in runs) for name,runs in times.items()}
        peak = torch.cuda.max_memory_allocated()/2**20
        print('median',rates,'peak tensor MiB',peak,flush=True)
        data['results'].append(dict(lanes=n,peak_allocated_MiB=peak,noise_setup_s=noise_s,scalar_matches=matches,
            max_cost_delta=delta,untimed_gpu=check,median_steps_per_s=rates,timings=times,records=expected))
        del engines,ref


if __name__=='__main__':
    main()
