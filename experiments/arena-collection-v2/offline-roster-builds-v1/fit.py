"""Joint, outcome-weighted distillation from a frozen planner and build priorities."""
from runs import *
import torch.nn.functional as F
from batch import cost
import gc

def train(name):
    torch.manual_seed(9525)
    PARENT=D/'parents'/name
    r.D=PARENT
    tic=time.monotonic()
    folder=D/'models'/name
    info=r.read(D/('sling.json' if name in ('streamer','lucky') else 'retry.json' if name=='loud' else 'collect.json'))
    records=[x for x in info['records'][name] if x['seed']<TRAIN+1000]
    start=TRAIN+offset(name)
    seeds=sorted(x['seed'] for x in records)
    assert seeds==list(range(start,start+12))
    def utility(x):
        return (2000*int(x['outcome']!='death')+x['kills']+1.1*x['passive']+
                .30*x['income']+4*x['bonus']+.2*x['banked']+50*x['wave'])
    moves=[];shops=[]
    for rec in records:
        seed=rec['seed']
        q=r.weights(D/'data'/name/f'{seed}.pt')
        won=rec['outcome']!='death'
        place=sum(utility(d)>utility(rec) for d in records)
        weight_run=1.5-place/12
        x,h,near,b,raw,adj,action,w,t,kills,passive=q['move']
        j=torch.arange(len(w));a=(j+2).clamp_max(len(w)-1)
        a=torch.where(w[a]==w,a,j)
        dk=(kills[a]-kills).clamp(0,5);dp=(passive[a]-passive).clamp(0,5)
        assert (dp<=dk).all()
        weight=weight_run*(1+.15*dk+.45*dp)
        if not won:weight*=torch.where(w==rec['wave'],.08,.48)
        moves.append([torch.cat([x,h.flatten(1),near,b],1),raw,adj,action,weight])
        if q['shop']:
            o,mask,y,sw=q['shop']
            assert not mask.gather(1,y[:,None]).any()
            value=torch.ones(len(y)) if won else torch.where(sw>=rec['wave']-2,.2,.6)
            # The next wave and final outcome assign credit to the preceding shop.
            follow=torch.tensor([x['kills']+x['passive']+.25*x['income']+3*x['bonus']+.2*x['banked'] for x in rec['waves']])
            value*=weight_run*(1+.004*follow[sw].clamp(0,250))
            shops.append([o,mask,y,value])
    move=[torch.cat(q).cuda() for q in zip(*moves)]
    shop=[torch.cat(q).cuda() for q in zip(*shops)]
    del moves,shops
    m,net,parts=r.policies(True)
    orig={k:{n:p.detach().cpu().clone() for n,p in v.named_parameters()} for k,v in parts.items()}
    for v in parts.values():v.cuda().requires_grad_(True).eval()
    optim=torch.optim.AdamW([dict(params=list(v.parameters()),lr=4e-5 if k=='shop' else 9e-6) for k,v in parts.items()],weight_decay=.002)
    params=[p for v in parts.values() for p in v.parameters()]
    nm,ns=len(move[0]),len(shop[0])
    print(name,nm,'movement samples',ns,'shop decisions')
    logs=[]
    for epoch in range(3):
        batches=torch.randperm(nm,device='cuda').split(512)
        assert ns>=len(batches)
        history=[]
        for i,j in zip(batches,torch.randperm(ns,device='cuda').tensor_split(len(batches))):
            rows,prev,adj,action,weight=[t[i] for t in move]
            o,mask,y,value=[t[j] for t in shop]
            raw=cost(m,rows)
            if not epoch and not history:
                error=(prev-raw).abs().max().item()
                assert error<.03,error
            old=rows[:,1360:1369]-adj
            logits=old+prev-raw
            kl=F.kl_div(logits.log_softmax(-1),old.softmax(-1),reduction='batchmean')
            lm=(F.cross_entropy(logits,action,reduction='none')*weight).sum()/weight.sum()
            pred=net(o,mask).masked_fill(mask,-1e4)
            ls=(F.cross_entropy(pred,y,reduction='none')*value).sum()/value.sum()
            loss=lm+1.5*kl+.45*ls
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,.6,error_if_nonfinite=True)
            optim.step()
            history.append(torch.stack([lm,ls,kl]).detach())
        logs.append(torch.stack(history).mean(0).tolist())
        print(name,'epoch',epoch+1,[round(x,5) for x in logs[-1]])
    changes={k:sum((p.detach().cpu()-orig[k][n]).square().sum().item() for n,p in v.named_parameters())**.5 for k,v in parts.items()}
    assert all(0<x<float('inf') for x in changes.values()),changes
    dest=folder/'trained';dest.mkdir(parents=True,exist_ok=True)
    for k,v in parts.items():
        torch.save(v.cpu().state_dict(),dest/(('wr-shop' if k=='shop' else k)+'.pt'))
    data=dict(character=name,starting_weapon=(next(iter(TARGET[name]))+'_1' if TARGET[name] else None),target=TARGET[name],danger=5,arena='1.1 roster v1',warm_start=r.read(PARENT/'trained/trained.json')['hashes'],train_seeds=seeds,steps=sum(x['ticks'] for x in records),campaigns=len(records),movement=nm,shop=ns,epochs=3,seconds=time.monotonic()-tic,changes=changes,losses=logs,logit_error=error,parameters={k:sum(p.numel() for p in v.parameters()) for k,v in parts.items()},hashes={p.name:r.digest(p) for p in dest.glob('*.pt')})
    r.save(dest/'trained.json',data)
    r.D=folder
    _,_,loaded=r.policies(True)
    for k,part in loaded.items():
        assert all(torch.equal(x,parts[k].state_dict()[n]) for n,x in part.state_dict().items())
    print(name,'saved and verified',round(data['seconds'],2))
if __name__=='__main__':
    for name in sys.argv[1:] or NAMES:
        train(name)
        gc.collect();torch.cuda.empty_cache()
