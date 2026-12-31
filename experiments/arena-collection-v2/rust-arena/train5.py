"""Single timed offline PPO trial. Only writes a new local candidate and evidence."""
from copy import deepcopy
import hashlib, json, math, sys, time
from statistics import mean
from pathlib import Path
import numpy as np
import gpu_speed as g
from gpu_speed import torch

TRAIN, TEST, N = 81240001, 81340001, 256
BUDGET = 300
NAMES = ('temporal.pt','jepa.pt','refiner.pt')
ROOT = Path(sys.argv[1]).resolve()
clock = time.perf_counter

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name, value):
    with (ROOT/name).open('x') as f:
        json.dump(value,f,allow_nan=False,indent=2)

def metric(rows):
    return dict(waves=len(rows),clears=sum(r['outcome']=='timer_clear' for r in rows),
                **{k:mean(r[k] for r in rows) for k in ('damage','elapsed','kills','income')})

def brief(rows):
    q = metric(rows)
    return (f"score {100*q['clears']/len(rows):5.1f}% ({q['clears']}/{len(rows)})  "
            f"damage {q['damage']:5.1f}  time {q['elapsed']:4.1f}s  kills {q['kills']:.0f}")

@torch.inference_mode()
def rollout(m,engine,owners,src,start,training):
    seeds = list(range(start,start+N))
    if training:
        engine.samples = np.empty((180,N,1392),dtype='f')
    stats,results,_ = g.roll(m,engine,seeds,g.opening(src,17),g.samples(seeds),owners=owners)
    rows = [r for seed,r in results]
    assert all(r['wave']==17 and r['status'] in (1,2) for r in rows)
    return rows,stats

def prepare(trace,rows):
    # Trace stores only live rows. Invalid (padded) entries must never be used.
    ticks = np.array([int(r['ticks']) for r in rows])
    mask = np.arange(180)[:,None]*8 < ticks[None,:]
    final = np.array([[r['damage'],r['income']] for r in rows],dtype='f')
    counters = np.broadcast_to(final,(181,N,2)).copy()
    counters[:-1][mask] = trace[:,:,1390:][mask]
    dif = np.diff(counters,axis=0)
    assert np.all(dif>=0)
    reward = -dif[:,:,0]/38 + .001*dif[:,:,1]
    reward[(ticks-1)//8,np.arange(N)] += np.array([.7 if r['status']==2 else -1.4 for r in rows])
    for i in range(178,-1,-1):
        reward[i] += .89*reward[i+1]
    # Leave-one-episode-out, same build and time. Use no future input for actions.
    baseline = (reward.sum(axis=1,keepdims=True)-reward)/np.maximum(1,mask.sum(axis=1,keepdims=True)-1)
    adv = (reward-baseline)[mask].astype('f')
    adv = np.clip(adv/max(adv.std(),.02),-4,4)
    x = trace[mask]
    if not (np.isfinite(x).all() and np.all(x[:,1369]==0)
            and x[:,1388:1390].min()>=0 and x[:,1388:1390].max()<9):
        raise RuntimeError('Invalid trace')
    return torch.from_numpy(x).cuda(),torch.from_numpy(adv).cuda()

def update(parts,optim,params,trace,rows,deadline):
    data,adv = prepare(trace,rows)
    ref = (data[:,1360:1369]-data[:,1379:1388]).log_softmax(-1)
    action = data[:,1388].long()
    logs = []
    count = 0
    for ix in torch.randperm(len(data),device='cuda').split(768):
        if clock() >= deadline-.05:
            break
        raw = g.cost(parts,data[ix,:1370])
        old = data[ix,1370:1379]
        if not logs:
            err = (raw-old).abs().max().item()
            if not err < .002:
                raise RuntimeError(('on-policy replay mismatch',err))
        # Fixed planner; credit its sampled proposal, not the adjusted direction.
        lp = (ref[ix]+old-raw).log_softmax(-1)
        kl = (ref[ix].exp()*(ref[ix]-lp)).sum(1).mean()
        ratio = (lp-ref[ix]).gather(1,action[ix,None]).flatten().clamp(-5,5).exp()
        gain = torch.minimum(ratio*adv[ix],ratio.clamp(.85,1.15)*adv[ix])
        loss = -gain.mean()+1.2*kl
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,.6,error_if_nonfinite=True)
        optim.step()
        logs.append(torch.stack([loss.detach(),kl.detach(),norm]))
        count += len(ix)
    out = torch.stack(logs).mean(0).tolist() if logs else [0,0,0]
    return dict(samples=count,updates=len(logs),loss=out[0],kl=out[1],grad=out[2],
                replay_error=err if logs else None)

def train(m,engine,owners,parts,params,pins):
    optim = torch.optim.AdamW(params,lr=2.5e-6,weight_decay=.002,fused=True)
    history = []
    print('Training started: 300 seconds. Batch scores use different seeds, not a paired test.')
    start = clock()
    deadline = start+BUDGET
    with (ROOT/'batches.jsonl').open('x') as log:
        while True:
            i = len(history)
            before = clock()
            if deadline-before < (max(x['seconds'] for x in history[-6:])*.98 if history else 0):
                break
            src = (44,38)[i%2]
            first = TRAIN+i*N
            assert first+N <= TEST
            rows,stats = rollout(m,engine,owners,src,first,True)
            q = update(parts,optim,params,engine.samples,rows,deadline)
            del engine.samples
            now = clock()
            q.update(batch=i+1,seconds=now-before,elapsed=now-start,opening=src,first=first,
                     stats=stats,score=metric(rows))
            print(json.dumps(dict(**q,records=rows),allow_nan=False),file=log,flush=True)
            history.append(q)
            print(f"[{now-start:5.1f}/300s] #{i+1:02d} build {src:03d}  {brief(rows)}  updates {q['updates']}")
            if now>=deadline-.1:
                break
    elapsed = clock()-start
    calls = sum(x['stats']['movement_calls'] for x in history)
    samples = sum(x['samples'] for x in history)
    steps = sum(x['updates'] for x in history)
    print(f"Training complete in {elapsed:.1f}s: {len(history)*N:,} waves, {calls:,} decisions, {samples:,} samples, {steps} updates.")
    changes = {}
    for name,p,base in zip(NAMES,parts,m.pursuit):
        change = math.sqrt(sum((a.detach().cpu()-b).square().sum().item() for a,b in zip(p.parameters(),base.parameters())))
        assert math.isfinite(change) and change>0
        changes[name]=change
        torch.save(p.state_dict(),ROOT/'candidate'/name)
    hashes = {name:digest(ROOT/'candidate'/name) for name in NAMES}
    meta = dict(seconds=elapsed,policy='Loud W17 FP32 PPO',parent=pins,hashes=hashes,changes=changes,
                combat=digest(Path(g.lib._name)),calibration=digest(g.HERE/'profile.json'),
                parameters=sum(p.numel() for p in params),seed_range=[TRAIN,TRAIN+len(history)*N-1],
                decisions=calls,samples=samples,updates=steps,shop_calls=0,fallback=False,
                learning_rate=2.5e-6,discount=.89,interval=8,history=history)
    save('candidate/training.json',meta)
    return hashes

def main():
    (ROOT/'candidate').mkdir(exist_ok=False)
    assert torch.cuda.is_available()
    torch.manual_seed(81240001)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pins=g.run.check()
    m=g.move.Movement()
    assert m.styles[17][4]==1
    parts=tuple(deepcopy(p).cuda().requires_grad_(True).eval() for p in m.pursuit)
    params=[q for p in parts for q in p.parameters()]
    assert 2*sum(p.numel() for p in params)<=1536521
    for src in (38,44,45):
        g.opening(src,17)
    torch.backends.mha.set_fastpath_enabled(False)
    print('CUDA ready:',torch.cuda.get_device_name(),'| Wave 17 movement only | 16 workers')
    with g.planners(m,pins,16) as owners:
        with torch.inference_mode():
            engine=g.Engine(parts,N,True,True)
        hashes=train(m,engine,owners,parts,params,pins)
        assert g.run.check()==pins
        print('Strict checkpoint reload. Evaluating NEW paired seeds; no further updates.')
        for p in parts:
            p.requires_grad_(False)
        def load(trained):
            for p,base,name in zip(parts,m.pursuit,NAMES):
                if trained:
                    assert digest(ROOT/'candidate'/name)==hashes[name]
                    state=torch.load(ROOT/'candidate'/name,map_location='cpu',weights_only=True)
                else:
                    state=base.state_dict()
                p.load_state_dict(state,strict=True)
        results=[]
        with torch.inference_mode():
            for j,src in enumerate((44,38,45)):
                for candidate in (False,True):
                    load(candidate)
                    name='candidate' if candidate else 'current'
                    rows,stats=rollout(m,engine,owners,src,TEST+j*N,False)
                    print(f"Test {src:03d} {name:9s} {brief(rows)}")
                    results.append(dict(opening=src,policy=name,stats=stats,score=metric(rows),records=rows))
        paired=[]
        for i in range(0,len(results),2):
            x,y=[r['records'] for r in results[i:i+2]]
            assert [r['seed'] for r in x]==[r['seed'] for r in y]
            paired.extend(zip(x,y))
        gained=sum(b['status']>a['status'] for a,b in paired)
        lost=sum(b['status']<a['status'] for a,b in paired)
        n=gained+lost
        p=sum(math.comb(n,i) for i in range(gained,n+1))/(2**n)
        print('FINAL | Simulated wave 17 | paired comparison')
        for key,rows in zip(('Current  ','Candidate'),zip(*paired)):
            print(key,brief(rows))
        print(f"Gained {gained}, lost {lost}, tied {len(paired)-n}; one-sided paired p={p:.5f}.")
        save('evaluation.json',dict(results=results,gained=gained,lost=lost,p=p,
             parent=pins,hashes=hashes,shop_calls=0,fallback=False))
        print('Done. Candidate saved offline only. No live model changes.')
if __name__=='__main__':
    main()
