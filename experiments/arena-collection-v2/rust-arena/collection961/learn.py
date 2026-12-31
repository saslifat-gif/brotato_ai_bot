"""Cross-fitted continuation values from W20 outcomes. No shaped material reward."""
from data import *
from sparse import EXTRA,missing
from metrics import score,paired,diagnostic
TRAIN=ROOT/'runs/collection-heads-96320001'
def read_training():
    done=r.read(OUT/'complete.json')
    assert done['manifest']==sha(OUT/'manifest.json') and r.read(OUT/'manifest.json')['inputs']==provenance()
    parts=[];games=[]
    for i,h in enumerate(done['blocks']):
        path=OUT/f'block-{i}.json';assert sha(path)==h
        d=r.read(path);fn=OUT/f'forks-{i}.npz';assert d['hash']==sha(fn)
        with np.load(fn) as z:parts.append([z[k] for k in ('seed','arm','x','actions','state')])
        games+=d['rows']
    assert len(games)==324 and sum(g['counts'][0] for g in games)==done['calls']
    extra=r.read(EXTRA/'coverage.json')
    assert extra['script']==sha(D/'sparse.py') and extra['source']==sha(OUT/'complete.json')
    assert extra['exact_episodes'] and extra['hash']==sha(EXTRA/'sparse.npz')
    with np.load(EXTRA/'sparse.npz') as z:parts.append([z[k] for k in ('seed','arm','x','actions','state')])
    return games,[np.concatenate(v) for v in zip(*parts)]

def value_features(x,state):
    # Continuation model is a training-only nuisance estimate, never called by
    # the controller. Compare outcomes at a fixed horizon including opportunity
    # cost (remaining ground value, levels and build), not a sum of rewards.
    z=x[:,None,1450:1474].astype('d')
    level=z[:,:,13];xp=z[:,:,14]+state[:,:,3]-state[:,:1,3]
    for _ in range(6):
        due=(level+4)**2;level=level+(xp>=due);xp=np.where(xp>=due,xp-due,xp)
    progress=level+xp/(level+4)**2
    hp=state[:,:,4];cap=state[:,:,5];frac=hp/cap
    cash=z[:,:,12]+state[:,:,10]-state[:,:1,10]
    phase=z[:,:,10];remaining=z[:,:,11]-(state[:,:,8]-state[:,:1,8])/24
    # Diminishing marginal value of a spare coin and interactions are fitted
    # from wins, never set as fixed rewards or health penalties.
    rate=z[:,:,16];recovery=np.minimum(10,z[:,:,4]*rate)+np.maximum(0,z[:,:,5])*.09+z[:,:,7]-z[:,:,6]
    effective=hp*(1+z[:,:,2]/15)/(1-np.minimum(.6,z[:,:,3]))
    power=np.log1p(z[:,:,18]);dps=np.log1p(z[:,:,17])
    q=[frac,np.log1p(hp),np.log1p(cap),frac**2,frac*recovery,frac*remaining/60,
       effective,np.log1p(cash),cash/(1+phase),progress,progress/(1+phase),
       phase,phase**2,remaining,phase*remaining,power,dps,power/(phase+1),dps/(phase+1),
       z[:,:,2],z[:,:,3],z[:,:,8],recovery,z[:,:,4],z[:,:,9],z[:,:,15],z[:,:,22],
       np.log1p(state[:,:,6]),np.log1p(state[:,:,11]),np.log1p(np.maximum(0,state[:,:,11]-state[:,:,2]))]
    q+=[(z[:,:,21]==k).astype('d') for k in range(1,13)]
    return np.stack(np.broadcast_arrays(*q),2)

def continuation(games,seed,arm,x,state):
    wins={(g['seed'],g['arm']):g['win'] for g in games}
    y=np.array([wins[s,ARMS[a]] for s,a in zip(seed,arm)],'d')
    group=seed*10+arm
    _,ids,counts=np.unique(group,return_inverse=True,return_counts=True)
    weight=1/counts[ids]
    feat=value_features(x,state)
    q=np.zeros(state.shape[:2]);naive=np.zeros(len(y))
    # Hold every character/seed's entire matched set out together.
    for fold in range(3):
        test=((seed-96210001)//N)==fold;fit=~test
        base=feat[fit,0];mu=base.mean(0);sd=base.std(0).clip(.001)
        xx=(base-mu)/sd
        xx=np.column_stack([xx,np.ones(len(xx))]);w=weight[fit]
        yy=y[fit];coef=np.zeros(xx.shape[1]);penalty=np.eye(len(coef))*4;penalty[-1,-1]=0
        for _ in range(18):
            prob=1/(1+np.exp(-(xx@coef).clip(-30,30)))
            H=(xx.T*(w*prob*(1-prob)))@xx+penalty
            step=np.linalg.solve(H,xx.T@(w*(prob-yy))+penalty@coef)
            coef-=step
            if np.linalg.norm(step)<1e-8:break
        logit=((feat[test]-mu)/sd)@coef[:-1]+coef[-1]
        q[test]=1/(1+np.exp(-logit.clip(-25,25)))
        naive[test]=np.average(yy,weights=w)
    q[state[:,:,7]==1]=0
    assert np.isfinite(q).all() and q.max()<=1
    return q[:,1:],dict(brier=float(np.average((q[:,0]-y)**2,weights=weight)),
                    prior_brier=float(np.average((naive-y)**2,weights=weight)),n_campaigns=len(counts))
def embed(net,x):
    return torch.cat([infer(net,b,True) for b in torch.from_numpy(x).cuda().split(128)])
def fit(net,f,target,eco,arm):
    joint=arm=='joint'
    torch.manual_seed(96310001)
    head=Heads().cuda()
    head.mu.copy_(f.mean((0,1)));head.sd.copy_(f.std((0,1)).clamp_min(.12))
    start={k:a.detach().clone() for k,a in head.named_parameters()}
    optimiser=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.004)
    updates=0;log=[]
    # Q estimates the probability of eventual victory. Centering also learns
    # within-snapshot differences rather than just which waves are easier.
    def center(v):return v-v.mean(1,keepdim=True)
    for epoch in range(10):
        metrics=[]
        for ix in torch.randperm(len(f),device='cuda').split(384):
            pred,aux=head(f[ix]);val=target[ix]
            prob=pred.sigmoid()
            base=F.binary_cross_entropy_with_logits(pred,val)
            rank=F.smooth_l1_loss(center(prob)*80,center(val)*80,beta=.25)
            econ=F.smooth_l1_loss(aux,eco[ix])
            loss=base+rank+(.5*econ if joint else 0)
            optimiser.zero_grad(set_to_none=True);loss.backward()
            if not updates:
                for component in [head.stem,head.value]+([head.economy] if joint else []):
                    assert sum(float(p.grad.abs().sum()) for p in component.parameters())>0
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimiser.step();updates+=1
            metrics.append(torch.stack([base,rank,econ]).detach())
        z=torch.stack(metrics).mean(0).tolist()
        log.append(dict(epoch=epoch+1,value_bce=z[0],paired_q_error=z[1],economy_error=z[2],updates=updates))
        print(arm,log[-1],flush=True)
    change={k:float((p.detach()-start[k]).norm()) for k,p in head.named_parameters()}
    assert all(v>0 for k,v in change.items() if joint or not k.startswith('economy'))
    if not joint:assert not any(v for k,v in change.items() if k.startswith('economy'))
    assert not any(p.grad is not None for p in net.parameters())
    params=net.counts();params['heads']=sum(p.numel() for p in head.parameters())
    assert sum(params.values())<=2536521 and sum(params.values())-params['shop']<=1536521 and params['shop']<=1000000
    path=TRAIN/arm;path.mkdir()
    torch.save(head.state_dict(),path/'heads.pt');torch.save(optimiser.state_dict(),path/'optimizer.pt')
    test=Heads().cuda();test.load_state_dict(r.weights(path/'heads.pt'),strict=True)
    assert torch.equal(test(f[:128])[0],head(f[:128])[0])
    info=dict(arm=arm,parent=BASE,hash=sha(path/'heads.pt'),optimizer=sha(path/'optimizer.pt'),updates=updates,
              parameters=params,n=sum(params.values()),loss=log,change=change,samples=len(f),mpc=False,fallback=False)
    r.save(path/'checkpoint.json',info)
    return info

def main():
    games,(seed,arm,x,actions,state)=read_training()
    expected=set(r.read(OUT/'manifest.json')['seeds'])
    assert {g['seed'] for g in games}==expected and len(expected)==81
    assert set(seed)<=expected and set(x[:,1471])=={gear.TRAIT[k] for k in ROSTER}
    assert all(g['counts'][1]==0 for g in games if g['seed'] not in set(seed))
    assert (actions[:,15]==1).all()
    root=state[:,:1];dif=state[:,1:]-root
    q,diagnostics=continuation(games,seed,arm,x,state)
    # Short-horizon effects: damage (no passive drain), realized recovery
    # (no level gain), paid material value, XP, kills and death.
    econ=np.concatenate([np.arcsinh(dif[:,:,[0,1,2,3,6]]),(dif[:,:,7:8]==1).astype('d')],2)
    stats={}
    for j,key in enumerate(ARMS[:4]):
        i=arm==j;rows=games[j::4]
        stats[key]=dict(metrics=score(rows),matched=paired(games[::4],rows),
                        audit=audit(np.array([g['counts'] for g in rows]).sum(0)),
                        short=diagnostic(actions[i],state[i],STAGES,q[i]))
        print(key,stats[key]['metrics']['wins'],'/81',flush=True)
    data=dict(sources=provenance(),fit_hash=sha(OUT/'complete.json'),episodes=len(games),states=len(x),
        futures=9*len(x),train_only=True,files={k:sha(D/k) for k in ('learn.py','metrics.py')},estimator=diagnostics,
        metrics=stats,cloned_ticks=int(dif[:,:,8].sum()),active_training_steps=0,mpc=False,fallback=False)
    data.update(sparse=sha(EXTRA/'coverage.json'),sampled_seeds=len(set(seed)),
                coverage=dict(Counter(ROSTER[(s-1)%len(ROSTER)] for s in seed)))
    print('Training inputs',diagnostics,len(x),'snapshots',data['coverage'],flush=True)
    if sys.argv[1:]==['--preflight']:return
    assert sys.argv[1:]==['--train']
    TRAIN.mkdir(exist_ok=False)
    r.save(TRAIN/'diagnosis.json',data)
    net=load()
    with torch.no_grad():f=embed(net,x)
    assert f.shape==(len(x),9,146) and f.isfinite().all()
    models=[fit(net,f,torch.tensor(q,dtype=torch.float32,device='cuda'),
                torch.tensor(econ,dtype=torch.float32,device='cuda'),k) for k in ('q_only','joint')]
    assert provenance()==data['sources']
    r.save(TRAIN/'complete.json',dict(diagnosis=sha(TRAIN/'diagnosis.json'),models=models,
        optimizations=sum(y['updates'] for y in models),frozen_embedding_calls=len(x),policy_training_steps=0))
if __name__=='__main__':main()
