"""One movement-only PPO update. Closed recordings supply combat stats only."""
from lab import *
import shutil,math
START=71242001
BATCHES=3
OUT=D/'challenger'/'trained'
STYLES['mix']=(4,4,26,4,1,.5)
@torch.no_grad()
def collect():
    engine=Lab(128,4,True)
    rec=[];moves=[]
    try:
        for i in range(BATCHES):
            games=[game(START+128*i+j,38 if j%4==0 else 44,('center','mix')[(j//4)%2]) for j in range(128)]
            rows,batches=engine.combat(games,17,training=True)
            for g,row,b in zip(games,rows,batches):
                assert len(b)==11 and row['status'] in (1,2)
                rec.append(record(g,row));moves.append(b)
            print('train batch',i+1,groups(rec[-128:]),flush=True)
        assert sum(q['ticks'] for q in rec)==sum(engine.sizes)
    finally:
        engine.close()
    return rec,moves

def advantage(records,batches):
    # Score the sampled proposal by its realized consequences after the fixed
    # planner. Cumulative counters are sampled at the START of each interval.
    # Keep same-build/time baselines out of their own rollout.
    gains=[];keys=[]
    for q,b in zip(records,batches):
        dmg=b[9].tolist()+[q['damage']];income=b[10].tolist()+[q['income']]
        ret=[];v=0.
        for i in reversed(range(len(dmg)-1)):
            assert dmg[i+1]>=dmg[i] and income[i+1]>=income[i]
            reward=-(dmg[i+1]-dmg[i])/38+.001*(income[i+1]-income[i])
            if i==len(dmg)-2:reward+=.7 if q['clear'] else -1.4
            v=reward+.89*v;ret.append(v)
        gains.extend(reversed(ret))
        keys.extend((q['source'],q['style'],int(t)//24) for t in b[8].tolist())
    # Cross-fit by episode parity within groups of eight to avoid leaking
    # future information into inference or subtracting the rollout's own return.
    folds=torch.cat([torch.full((len(b[0]),),((q['seed']-START)//8)%2) for q,b in zip(records,batches)])
    y=torch.tensor(gains);idx={k:i for i,k in enumerate(sorted(set(keys)))}
    bucket=torch.tensor([idx[k] for k in keys]);a=torch.zeros_like(y)
    for f in (0,1):
        mask=folds!=f
        n=torch.bincount(bucket[mask],minlength=len(idx))
        total=torch.bincount(bucket[mask],weights=y[mask],minlength=len(idx))
        a[~mask]=(y[~mask]-(total/n.clamp_min(1))[bucket[~mask]])
    assert torch.isfinite(a).all() and a.std()>.01
    return (a/a.std()).clamp(-4,4)
def train():
    OUT.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(40517)
    started=time.perf_counter()
    records,batches=collect()
    save('training-rollouts.json',records)
    adv=advantage(records,batches)
    x,h,near,base,old_raw,applied,act=[torch.cat(col).cuda() for col in list(zip(*batches))[:7]]
    del batches
    adv=adv.cuda()
    assert (base[:,9]==0).all() and torch.isfinite(applied).all() and len(adv)==len(act)
    data=torch.cat((x,h.flatten(1),near,base),dim=1).contiguous()
    assert data.shape[1]==1370
    m,_,parts=r.policies(True)
    counts={k:sum(v.numel() for v in p.parameters()) for k,p in parts.items()}
    assert sum(v for k,v in counts.items() if k!='shop')<=1536521 and counts['shop']<=1000000
    del parts['shop']
    params=[]
    for v in parts.values():
        v.eval().cuda().requires_grad_(True)
        params.extend(v.parameters())
    init={k:[p.detach().clone() for p in v.parameters()] for k,v in parts.items()}
    optim=torch.optim.AdamW(params,lr=1.25e-5,weight_decay=.002)
    # For both styles sharp=1. The fixed guide and pressure offsets remain
    # at their collected values, exactly as in the project's prior PPO update.
    ref=(base[:,:9]-applied).log_softmax(-1)
    assert act.min()>=0 and act.max()<9
    history=[]
    for epoch in range(3):
        log=[]
        for ix in torch.randperm(len(data),device='cuda').split(384):
            raw=cost(m,data[ix])
            if not epoch and not log:
                err=(raw-old_raw[ix]).abs().max().item()
                print('raw replay error',err,flush=True)
                assert err<.015
            lp=(ref[ix]+old_raw[ix]-raw).log_softmax(-1)
            kl=(ref[ix].exp()*(ref[ix]-lp)).sum(1).mean()
            ratio=(lp-ref[ix]).gather(1,act[ix,None]).squeeze(1).clamp(-5,5).exp()
            loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.85,1.15)*adv[ix]).mean()+1.2*kl
            optim.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(params,.6,error_if_nonfinite=True)
            optim.step()
            log.append(torch.stack([loss.detach(),kl.detach(),grad]))
        epochlog=torch.stack(log).mean(0).tolist()
        print('epoch',epoch+1,'loss,KL,grad',epochlog,flush=True)
        history.append(epochlog)
    change={k:math.sqrt(sum((p-q).detach().square().sum().item() for p,q in zip(v.parameters(),init[k]))) for k,v in parts.items()}
    assert all(math.isfinite(v) and v>0 for v in change.values())
    for k,v in parts.items():torch.save(v.cpu().state_dict(),OUT/(k+'.pt'))
    shutil.copyfile(r.D/'trained/wr-shop.pt',OUT/'wr-shop.pt')
    hashes={f:r.digest(OUT/f) for f in FILES}
    assert hashes['wr-shop.pt']==PINS['wr-shop.pt'] and all(hashes[k]!=PINS[k] for k in FILES[:-1])
    meta=dict(architecture='Loud SMG burst:radius movement PPO; stock shop v3',arena='offline-loud-w17-pursuit',
        arena_hash=r.digest(BASE/'combat.dll'),device='cuda',hashes=hashes,parent={f:PINS[f] for f in FILES},
        parameters=counts,train_seeds=[q['seed'] for q in records],screen_seeds=list(range(71241001,71241065)),
        training=groups(records),movement_decisions=sum(q['ticks'] for q in records),shop_calls=0,
        samples=len(data),updates=3*math.ceil(len(data)/384),epochs=history,changes=change,
        reward='local damage, terminal survival and materials; discount .89 per sampled interval',seconds=time.perf_counter()-started)
    save('challenger/trained/trained.json',meta)
    r.D=OUT.parent
    _,_,reloaded=r.policies(True)
    for k,v in parts.items():
        assert all(torch.equal(p,q) for p,q in zip(v.parameters(),reloaded[k].parameters()))
    print('strict reload OK',meta['movement_decisions'],len(data),change,flush=True)
if __name__=='__main__':train()
