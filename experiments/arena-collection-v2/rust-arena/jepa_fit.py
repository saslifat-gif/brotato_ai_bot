"""Direct JEPA learner. Frozen future-only target; no actor, refiner or shop updates."""
import shutil, json, time, math, copy
from jepa_data import OUT, TEST, TRAIN, NTRAIN, HOLD, NHOLD, sw, ft, digest, torch, np, tune, score
import runner
from torch.nn import functional as F

CAND=OUT/'candidate'
EPOCHS=8

def predict(net,x):
    return net.predict(x[:,:216],x[:,216:1296].reshape(-1,5,216),x[:,1296:1360])

def load():
    with np.load(OUT/'targets.npz') as data:
        s,x,y=[torch.from_numpy(data[name]) for name in ('seed','x','y')]
    assert set(s.tolist())==set(range(TRAIN,TRAIN+NTRAIN))|set(range(HOLD,HOLD+NHOLD))
    assert set(s.tolist()).isdisjoint(range(TEST,TEST+64))
    return s,x,y

@torch.no_grad()
def encode(net,x,y):
    # Anchor a 24-dim target encoder to the parent's coordinates for compatibility
    # with the frozen refiner. Its inputs are ONLY future trajectory descriptors.
    # Fit by ridge regression on training episodes, never on the holdout.
    z=torch.cat([predict(net,b.cuda()).cpu() for b in x.split(768)])
    mean=z.mean((0,1))
    std=z.std((0,1)).clamp_min(.1)
    features=y.flatten(2)
    mu=features.mean((0,1))
    scale=features.std((0,1)).clamp_min(.05)
    a=((features-mu)/scale).reshape(-1,48)
    b=((z-mean)/std).reshape(-1,24)
    gram=a.T@a/len(a)
    w=torch.linalg.solve(gram+.01*torch.eye(48),a.T@b/len(a))
    assert torch.isfinite(w).all() and torch.linalg.matrix_rank(w)>=12
    return dict(mu=mu,scale=scale,w=w,mean=mean,std=std)

def targets(y,enc):
    f=(y.flatten(2)-enc['mu'])/enc['scale']
    embedding=(f@enc['w']).clamp(-5,5)
    return embedding,(y[:,:,3,10]>0).float()

def evaluate(net,x,y,enc):
    with torch.no_grad():
        target,hit=targets(y,enc)
        z=torch.cat([predict(net,b.cuda()).cpu() for b in x.split(768)])
        logits=F.linear(z,net.readout.weight.cpu(),net.readout.bias.cpu()).squeeze(-1)
        norm=(z-enc['mean'])/enc['std']
        risk=logits.sigmoid()
        err=(risk-hit).square()
        can_choose=(hit.amax(1)>hit.amin(1))
        action=risk.argmin(1)
        loss=hit[torch.arange(len(hit)),action]
        return dict(states=len(x),branches=hit.numel(),hit_freq=hit.mean().item(),
            brier=err.mean().item(),log_loss=F.binary_cross_entropy_with_logits(logits,hit).item(),
            latent_mse=(norm-target).square().mean().item(),mean_predicted_risk=risk.mean().item(),
            mixed_states=int(can_choose.sum()),avoidable_hit_rate=loss[can_choose].mean().item(),
            min_risk_move_damage=y[torch.arange(len(hit)),action,3,10].mean().item())

def fit():
    torch.manual_seed(TRAIN)
    folder=CAND/'trained'
    folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    runner.D=ft.SOURCE
    model,shop,parts=runner.policies(True)
    for m in parts.values():m.requires_grad_(False).eval()
    net=model.jepa.cuda()
    s,x,y=load()
    train=s<HOLD
    xt,yt=x[train],y[train]
    enc=encode(net,xt,yt)
    torch.save(enc,OUT/'target_encoder.pt')
    target,labels=targets(yt,enc)
    norm_mean,norm_scale=enc['mean'].cuda(),enc['std'].cuda()
    inputs,truth,hit=xt.cuda(),target.cuda(),labels.cuda()
    base=copy.deepcopy(net).eval().requires_grad_(False)
    net.requires_grad_(True).train()
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==255920
    opt=torch.optim.AdamW(net.parameters(),lr=8e-5,weight_decay=.002,fused=True)
    hist=[]
    print(f'JEPA-only training | {len(inputs):,} states | {hit.numel():,} futures | one-second damage rate {hit.mean().item():.2%}')
    for epoch in range(EPOCHS):
        logged=[]
        for i in torch.randperm(len(inputs),device='cuda').split(512):
            f=inputs[i]
            z=predict(net,f)
            risk_logits=net.readout(z).squeeze(-1)
            normalized=(z-norm_mean)/norm_scale
            emb=F.smooth_l1_loss(normalized,truth[i])
            risk=F.binary_cross_entropy_with_logits(risk_logits,hit[i])
            with torch.no_grad():orig=predict(base,f)
            anchor=((z-orig)/norm_scale).square().mean()
            loss=emb+.65*risk+.06*anchor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            logged.append(torch.stack((emb,risk,anchor)).detach())
        stats=torch.stack(logged).mean(0).tolist()
        hist.append(dict(epoch=epoch+1,updates=len(logged),latent=stats[0],risk=stats[1],anchor=stats[2]))
        print(f"JEPA {epoch+1}/{EPOCHS} | latent loss {stats[0]:.5f} | hit log loss {stats[1]:.5f}",flush=True)
    net.eval()
    for name in ft.FILES:
        if name!='jepa.pt':shutil.copyfile(ft.SOURCE/'trained'/name,folder/name)
        else:torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},folder/name)
    hashes={k:digest(folder/k) for k in ft.FILES}
    assert [k for k in hashes if hashes[k]!=sw.parent['hashes'][k]]==['jepa.pt']
    change={k:float(sum((p-q).detach().square().sum() for p,q in zip(getattr(net,k).parameters(),
              getattr(base,k).parameters())).sqrt()) for k in ('context','predictor','readout')}
    assert min(change.values())>0
    notes=dict(hashes=hashes,parent=sw.parent['hashes'],train_seeds=list(range(TRAIN,TRAIN+NTRAIN)),
          starting_weapon='weapon_ghost_flint_1',character='loud',danger=5,trainable=255920,
          train_states=len(xt),action_futures=hit.numel(),history=hist,change_l2=change,
          epochs=EPOCHS,updates=sum(r['updates'] for r in hist),fit_seconds=time.monotonic()-start,
          fallback=False,encoder=digest(OUT/'target_encoder.pt'),trainer=digest(ft.HERE/'jepa_fit.py'))
    ft.save(folder/'trained.json',notes)
    runner.D=CAND
    reloaded,_,_=runner.policies(True)
    for k,v in net.state_dict().items():
        assert torch.equal(v.cpu(),reloaded.jepa.state_dict()[k])
    # Fixed training length. Holdout is read once for the final paired forecast report.
    before=evaluate(base,x[~train],y[~train],enc)
    after=evaluate(reloaded.jepa.eval().cuda(),x[~train],y[~train],enc)
    ft.save(OUT/'forecast.json',dict(before=before,after=after,seeds=list(range(HOLD,HOLD+NHOLD))))
    print(f"Unseen futures | latent MSE {before['latent_mse']:.4f} -> {after['latent_mse']:.4f} | "
          f"hit Brier {before['brier']:.4f} -> {after['brier']:.4f} | lower is better",flush=True)

@torch.no_grad()
def compare():
    tune.rank=score
    engine=sw.Engine(128,4,{'loud':ft.SOURCE,'trained':CAND})
    try:
        games=[sw.game(seed,False,None,kind) for seed in range(TEST,TEST+64) for kind in ('loud','trained')]
        rows,calls=ft.play(engine,games,False,0,'JEPA D5 PAIRED')
        a,b=rows[::2],rows[1::2]
        assert [q['seed'] for q in a]==[q['seed'] for q in b]==list(range(TEST,TEST+64))
        won=lambda q:q['outcome']!='death'
        plus=sum(not won(u) and won(v) for u,v in zip(a,b))
        minus=sum(won(u) and not won(v) for u,v in zip(a,b))
        n=plus+minus
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(plus,minus)+1))/2**n)
        report=dict(before=sw.stats(a),after=sw.stats(b),gained=plus,lost=minus,paired_p=p,
           hashes=sw.read(CAND/'trained/trained.json')['hashes'],parent=sw.parent['hashes'],fallback=False,
           combined_ms_per_active_decision=float(sum(engine.timing))*1000/calls)
        ft.save(OUT/'paired-episodes.json',rows)
        ft.save(OUT/'evaluation.json',report)
        print(f"JEPA D5 | original {report['before']['wins']}/64 | trained {report['after']['wins']}/64 | +{plus} -{minus}")
        print('Finished. Isolated models; no changes to sweep or live play.')
    finally:engine.close()

if __name__=='__main__':
    fit()
    torch.cuda.empty_cache()
    compare()
