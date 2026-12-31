"""Joint clipped policy gradients, full-campaign Monte Carlo returns, frozen w17 and MPC."""
from campaign_v4 import D, PINS, ORIGINAL, TRAIN, TEST, r, torch, time, Counter, sys
from batch import cost
from policy_v4 import make_net, blend, ROLES
import torch.nn.functional as F


def data(folder):
    result=r.read(folder/'results.json');games=result['records']
    seeds=sorted(g['seed'] for g in games)
    assert seeds==list(range(TRAIN,TRAIN+len(games))) and max(seeds)<TEST
    moves=[];menus=[];totals=Counter()
    for seed in seeds:
        q=r.weights(folder/f'{seed}.pt');rec=q['record']
        assert rec['seed']==seed
        wins=rec['outcome']!='death'
        # Use a shared outcome on all waves; the local terms only shape credit.
        score=2*int(wins)+.08*rec['wave']+.2*(rec['outcome']=='boss_clear')-.001*rec['damage']
        x,h,near,b,prev,adj,act,w,t,dmg,inc=q['move']
        assert not (w==17).any()
        j=torch.arange(len(w));later=(j+2).clamp_max(len(w)-1)
        later=torch.where(w[later]==w,later,j)
        target=score-.04*(dmg[later]-dmg)+.03*(inc[later]-inc).clamp(0,6)
        moves.append((torch.cat([x,h.flatten(1),near,b],1),prev,adj,act,w,target))
        if q['shop']:
            o,pad,prior,action,old,sw=q['shop']
            assert not pad.gather(1,action[:,None]).any()
            idx=torch.arange(len(action))
            chosen=o[idx,action,100:100+len(ROLES)].argmax(1)
            totals.update(ROLES[i] for i in chosen.tolist())
            # Include following-wave damage, not just a menu score or teacher pick.
            waves=r.read(folder/f'{seed}.json')['waves']
            future=torch.tensor([row['damage_taken'] for row in waves])[sw]
            menus.append((o,pad,prior,action,old,sw,score-.004*future))
    def normalize(samples):
        *arrays,wave,target=[torch.cat(q) for q in zip(*samples)]
        advantage=target.clone()
        for w in wave.unique():
            j=wave==w
            y=target[j];advantage[j]=(y-y.mean())/y.std(unbiased=False).clamp_min(.4)
        assert torch.isfinite(advantage).all()
        return arrays+[advantage.clamp(-3,3)]
    print('shop training choices',dict(totals))
    return normalize(moves),normalize(menus),seeds,result['summary']


def objective(new,old,act,adv):
    old=old.log_softmax(1);new=new.log_softmax(1)
    ratio=(new-old).gather(1,act[:,None]).squeeze(1).exp()
    kl=(old.exp()*(old-new)).sum(1).mean()
    return -torch.minimum(adv*ratio,adv*ratio.clamp(.88,1.12)).mean()+.3*kl,kl


def train(folder):
    torch.manual_seed(81531);tic=time.monotonic();r.D=ORIGINAL
    move,shop,seeds,summary=data(folder)
    m,oldshop,parts=r.policies(True);parts['shop']=net=make_net(oldshop)
    orig={k:{n:p.detach().clone() for n,p in v.named_parameters()} for k,v in parts.items()}
    for model in parts.values():model.cuda().eval().requires_grad_(True)
    optim=torch.optim.AdamW([dict(params=list(v.parameters()),lr=3e-5 if k=='shop' else 4e-6) for k,v in parts.items()],weight_decay=0.)
    params=[p for v in parts.values() for p in v.parameters()]
    nm=len(move[0]);ns=len(shop[0]);history=[]
    print('examples',nm,ns,flush=True)
    for epoch in range(3):
        batches=torch.randperm(nm).split(768);losses=[]
        for i,j in zip(batches,torch.randperm(ns).tensor_split(len(batches))):
            rows,prev,adj,act,adv=[x[i].cuda() for x in move]
            o,pad,prior,y,old,val=[x[j].cuda() for x in shop]
            raw=cost(m,rows)
            before=rows[:,1360:1369]-adj
            now=blend(net(o,pad),prior,pad)
            if not epoch and not losses:
                errors=[float((prev-raw.detach()).abs().max()),float((now.detach()-old).abs().max())]
                print('warm start errors',errors);assert max(errors)<.01
            lm,km=objective(before+prev-raw,before,act,adv)
            ls,ks=objective(now,old,y,val)
            optim.zero_grad(set_to_none=True);(lm+ls).backward()
            torch.nn.utils.clip_grad_norm_(params,.7,error_if_nonfinite=True);optim.step()
            losses.append(torch.stack((lm,ls,km,ks)).detach())
        history.append(torch.stack(losses).mean(0).tolist());print('epoch',epoch+1,history[-1])
    change={k:sum((p.detach().cpu()-orig[k][n]).square().sum().item() for n,p in v.named_parameters())**.5 for k,v in parts.items()}
    assert all(0<x<float('inf') for x in change.values())
    assert net.input.weight[:,100:].abs().sum()>0
    dest=D/'trained';dest.mkdir()
    for k,v in parts.items():
        path=dest/(('shop-v4' if k=='shop' else k)+'.pt');torch.save(v.cpu().state_dict(),path)
        v.load_state_dict(r.weights(path),strict=True)
    meta=dict(train_seeds=seeds,parent=PINS,changes=change,steps=summary['steps'],movement=nm,menus=ns,epochs=history,
        parameters={k:sum(p.numel() for p in v.parameters()) for k,v in parts.items()},warm_start_errors=errors,
        seconds=time.monotonic()-tic,hashes={p.name:r.digest(p) for p in dest.glob('*.pt')})
    r.save(dest/'trained.json',meta);print('saved',dest,change,meta['parameters'])

if __name__=='__main__':train(D/sys.argv[1])
