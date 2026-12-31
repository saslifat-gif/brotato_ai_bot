"""Offline 10M active-decision fine-tune of only the Ghost Flint forecast Transformer."""
import ctypes as ct
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
from statistics import mean
import copy,math,time,sys
import numpy as np
import attention as tx
from attention import torch,sw,save,digest,D,runner,g,inputs
from torch.nn import functional as F

ROOT=D.parent
OUT=ROOT/'runs/flint-transformer10-86710001'
DLL=ROOT/'target/attention8671/labels.dll'
START,TEST,CHECK=86710001,86810001,86910001
GOAL=10_000_000
STRIDE=48
LR=3e-5
EPOCHS=2
PIN=sw.read(tx.OUT/'manifest.json')['candidate']
m=g.m

@contextmanager
def labels():
    lib=ct.CDLL(str(DLL))
    for k in ('create','destroy','start','observe','tick','result','configure','counters','choose','steer','collect_moves'):
        src=getattr(g.lib if k=='collect_moves' else m.lib,k)
        fn=getattr(lib,k)
        fn.argtypes=src.argtypes
        fn.restype=src.restype
    lib.measure.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.measure.restype=ct.c_int
    assert lib.tests()==0
    with patch.object(m,'lib',lib),patch.object(g,'lib',lib),patch.object(m.native,'native',lib), \
         patch.object(m.batch,'native',lib),patch.object(m.guide,'lib',lib),patch.object(m.route,'route',lib):
        yield

class Probe(g.Collector):
    def guide(self,games,w,obs,adj):
        steer=super().guide(games,w,obs,adj)
        mask=np.zeros(len(games),np.int32)
        values=np.empty((len(games),9),'f')
        # Validation: collect from the original arm only, score both models on it.
        keep=np.asarray([x.kind=='loud' for x in games])
        buckets={a:[] for _,a,k in self.blocks}
        self.data.append(buckets)
        def probe(lane,a,k):
            err=g.lib.measure(lane.ptr,k,a+w*11,STRIDE,mask.ctypes.data+4*a,values.ctypes.data+36*a)
            if err:raise ValueError(('futures',err))
            ids=mask[a:a+k].nonzero()[0]+a
            if len(ids):
                ids=ids[keep[ids]]
                if len(ids):buckets[a].append((obs[ids,:1360],values[ids]))
            steer(lane,a,k)
        return probe

def samples(engine):
    records=[pair for wave in engine.data for bucket in wave.values() for pair in bucket]
    x,y=[torch.from_numpy(np.concatenate(z)) for z in zip(*records)]
    assert x.shape==(len(y),1360) and y.shape==(len(x),9) and torch.isfinite(x).all() and torch.isfinite(y).all() and y.min()>=0
    engine.data.clear()
    return x.cuda(),y.cuda()

@contextmanager
def session(n,probe=True,paired=None):
    paths={'loud':tx.OUT}
    if paired:paths['trained']=paired
    def factory(updated):
        assert updated and runner.D in paths.values()
        policy,shop,parts=tx.load_policy(True)
        if runner.D==paired:
            policy.jepa=parts['forecast']=reload(paired)
        assert isinstance(policy.jepa,tx.ActionForecast)
        return policy,shop,parts
    with patch.object(runner,'policies',factory),patch.object(runner,'D',runner.D),torch.no_grad():
        engine=(Probe if probe else g.Collector)(n,min(6,n),paths)
    engine.data=[]
    try:yield engine
    finally:engine.close()

@torch.no_grad()
def check():
    def wave(probe):
        with session(12,probe) as e:
            result,_=e.combat([g.campaign(CHECK+i) for i in range(12)],1)
            if probe:
                x,y=samples(e)
                assert len(x)>90 and y.max()>0
            return result
    expected=wave(False)
    with labels():
        assert expected==wave(True)
    print('PASS: 12/12 original vs instrumented wave records identical. No fallback.',flush=True)

def reload(folder):
    meta=sw.read(folder/'checkpoint.json')
    assert all(meta['hashes'][k]==v for k,v in PIN.items() if k!='transformer.pt')
    return tx.verified(tx.ActionForecast(),folder/'transformer.pt',meta['hashes']['transformer.pt'])

def update(net,opt,x,damage):
    truth=(damage>0).float()
    net.train()
    logs=[]
    for epoch in range(EPOCHS):
        for i in torch.randperm(len(x),device=x.device).split(256):
            logits=net.predict(*inputs(x[i]))[:,:,0]
            loss=F.binary_cross_entropy_with_logits(logits,truth[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.encoder.parameters(),.7,error_if_nonfinite=True)
            opt.step()
            logs.append(torch.stack((loss.detach(),norm.detach())))
    net.eval()
    loss,grad=torch.stack(logs).mean(0).tolist()
    assert grad>0 and math.isfinite(loss)
    return dict(loss=loss,grad=grad,updates=len(logs),samples=len(x),branches=len(x)*9,hit_freq=float(truth.mean()))

@torch.no_grad()
def forecast(net,x,y):
    net=net.cuda().eval()
    p=torch.cat([net(*inputs(v)) for v in x.split(256)])
    truth=(y>0).float()
    mixed=truth.amin(1)!=truth.amax(1)
    i=p.argmin(1);j=torch.arange(len(p),device=y.device)
    return dict(states=len(y),branches=y.numel(),brier=float((truth-p).square().mean()),
        logloss=float(F.binary_cross_entropy(p,truth)),mixed=int(mixed.sum()),
        avoidable_hit_rate=float(truth[j,i][mixed].mean()),min_risk_damage=float(y[j,i].mean()),
        damage_rate=float(truth.mean()),mean_predicted=float(p.mean()))

def progress_line(message,*args,**kwargs):
    if isinstance(message,str) and message.startswith('TRANSFORMER TRAIN'):
        message=message.replace('test steps','active training steps')
    print(message,*args,**kwargs)

def trial():
    torch.manual_seed(START)
    frozen=tx.load_policy(True)[0].jepa
    learner=copy.deepcopy(frozen).cuda()
    learner.encoder.requires_grad_(True)
    opt=torch.optim.AdamW(learner.encoder.parameters(),lr=LR,weight_decay=.01)
    start=time.monotonic()
    steps=games=wins=shops=updates=states=0
    history=[]
    with labels(),session(128) as engine:
        rollout=engine.models['loud'].jepa
        while steps<GOAL:
            if (OUT/'STOP').exists():
                print('Stopped between batches.');return None
            batch=len(history)+1
            count=128 if not games else min(128,max(12,math.ceil((GOAL-steps)*games/steps)))
            ids=list(range(START+games,START+games+count))
            assert ids[-1]<TEST
            print(f'Batch {batch:02} | {steps:,} / {GOAL:,} combat decisions | {games} campaigns | {wins} clears',flush=True)
            with patch.object(g.t,'print',progress_line,create=True):
                rows,n=g.t.play(engine,[g.campaign(s) for s in ids],False,steps,'TRANSFORMER TRAIN')
            assert [r['seed'] for r in rows]==ids and all(r['collector'] and r['revised'] for r in rows)
            g.b.joblib.verify(rows)
            stats=g.report(rows)
            assert stats['moves']==stats['calls']==n
            steps+=n;games+=count;shops+=stats['shop_calls'];wins+=stats['wins']
            folder=OUT/f'batch-{batch:02}'
            folder.mkdir()
            save(folder/'episodes.json',rows)
            x,y=samples(engine)
            learn=update(learner,opt,x,y)
            states+=len(x);updates+=learn['updates']
            weights={k:v.detach().cpu() for k,v in learner.state_dict().items()}
            assert all(torch.equal(v,weights[k]) for k,v in frozen.named_buffers())
            delta=math.sqrt(sum(float((weights[k]-p).square().sum()) for k,p in frozen.named_parameters()))
            assert 0<delta<math.inf
            torch.save(weights,folder/'transformer.pt')
            hashes=dict(PIN)
            hashes['transformer.pt']=digest(folder/'transformer.pt')
            summary=dict(batch=batch,steps=steps,campaigns=games,wins=wins,shop_calls=shops,
                samples=states,branches=9*states,updates=updates,hashes=hashes,seeds=ids,delta=delta,
                batch_train=learn,batch_result=stats,elapsed=time.monotonic()-start,fallback=False)
            save(folder/'checkpoint.json',summary)
            # Preserve CUDA graph addresses, and load only a verified checkpoint.
            checked=reload(folder)
            addr=[p.data_ptr() for p in rollout.parameters()]
            rollout.load_state_dict(checked.state_dict(),strict=True)
            assert [p.data_ptr() for p in rollout.parameters()]==addr
            with torch.no_grad():
                assert torch.allclose(rollout(*inputs(x[:10])),learner(*inputs(x[:10])),atol=1e-5)
            history.append(summary)
            save(OUT/'progress.json',dict(phase='training' if steps<GOAL else 'testing',checkpoint=folder.name,**summary))
            print(f"CHECKPOINT {batch:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | D5 {stats['wins']}/{count} | wave {stats['mean_wave']:.2f} | damage {stats['mean_damage']:.1f} | income {stats['mean_income']:.1f}",flush=True)
            print(f"Risk loss {learn['loss']:.4f} | {updates:,} updates | {9*states:,} labelled futures | {steps/summary['elapsed']:,.0f} active steps/s",flush=True)
    assert steps==sum(x['batch_result']['moves'] for x in history)
    assert [s for q in history for s in q['seeds']]==list(range(START,START+games))
    save(OUT/'training.json',history)
    return folder

@torch.no_grad()
def evaluate(folder):
    seeds=list(range(TEST,TEST+64))
    print('FROZEN TEST | Original vs trained Transformer | 64 fresh matched seeds | excluded from training',flush=True)
    with labels(),session(128,paired=folder) as e:
        games=[]
        for seed in seeds:
            for kind in ('loud','trained'):
                x=g.campaign(seed);x.kind=kind;games.append(x)
        rows,n=g.t.play(e,games,False,0,'TEST')
        a,b=rows[::2],rows[1::2]
        assert [x['seed'] for x in a]==[x['seed'] for x in b]==seeds
        save(OUT/'paired-episodes.json',rows)
        g.b.joblib.verify(rows)
        x,y=samples(e)
        scores=[forecast(e.models[k].jepa,x,y) for k in ('loud','trained')]
        reports=[g.report(v) for v in (a,b)]
        assert sum(v['moves'] for v in reports)==n
        gained=sum(u['outcome']=='death' and v['outcome']!='death' for u,v in zip(a,b))
        lost=sum(u['outcome']!='death' and v['outcome']=='death' for u,v in zip(a,b))
        d=gained+lost
        p=min(1.,2*sum(math.comb(d,i) for i in range(min(gained,lost)+1))/2**d)
        result=dict(seeds=seeds,original=reports[0],trained=reports[1],forecast=scores,eval_calls=n,
            gained=gained,lost=lost,paired_p=p,hashes=[PIN,sw.read(folder/'checkpoint.json')['hashes']],
            max_delta=float(e.max_delta),fallback=False)
        save(OUT/'evaluation.json',result)
        for name,r,s in zip(('Original','Trained'),reports,scores):
            print(f"{name} D5 {r['wins']}/64 | wave {r['mean_wave']:.2f} | damage {r['mean_damage']:.1f} | materials {r['mean_income']:.1f} | Brier {s['brier']:.5f}")
        print(f'Gained {gained} lost {lost} | paired p={p:.4g} | no live changes')
        end=sw.read(OUT/'progress.json')
        end['phase']='done'
        save(OUT/'progress.json',end)

def main():
    print('LOUD GHOST FLINT D5 | 10,000,000 ACTIVE STEPS | Transformer risk training',flush=True)
    print('Offline only | Blue10 + pickup routing | actor, shop, refiner and memory frozen',flush=True)
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(0))
    g.setup()
    check()
    if '--check' in sys.argv:
        with labels(),session(12) as engine:
            engine.combat([g.campaign(CHECK+100+i) for i in range(12)],1)
            x,y=samples(engine)
            net=tx.load_policy(True)[0].jepa.cuda().requires_grad_(True)
            loss=F.binary_cross_entropy_with_logits(net.predict(*inputs(x))[:,:,0],(y>0).float())
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            print('Gradient smoke test only, no updates:',len(x),float(loss.detach()))
        return
    OUT.mkdir(exist_ok=False)
    save(OUT/'manifest.json',dict(training_start=START,testing_start=TEST,goal=GOAL,lr=LR,epochs=EPOCHS,
        stride=STRIDE,parent=PIN,labels='9 directions held 24 ticks, cumulative damage > 0',fallback=False,
        hashes={p.name:digest(p) for p in (DLL,D/'attention_targets.cpp',D/'attention.py',Path(__file__),
            D/'gather.cpp',D/'gather.py',D/'market.py',D/'blue10.py',D/'items.cpp',D/'buffs.inc',
            D/'combat.cpp',D/'weapons.inc',D/'route.cpp',D/'turn.cpp',D/'catalog.json')}))
    folder=trial()
    if folder and not (OUT/'STOP').exists():
        torch.cuda.empty_cache()
        evaluate(folder)
if __name__=='__main__':main()
