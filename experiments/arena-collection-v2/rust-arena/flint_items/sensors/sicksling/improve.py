"""One offline joint Slingshot specialization from the shared pilot."""
from sling import *
from pilot import gradient_check,losses,snapshot,TASKS
N=128
MODE='hybrid'

# In the development trial, early evasion cut W5/W7 damage but the same
# slow orbit lost half of W9 entrants. Switch back to the original orbit
# on W8-10, with the normal W11+ reactive guard in both arms.
class Engine(Engine):
    def wave(self,games,w,learn):
        if w==1:
            for i,g in enumerate(games):
                g.hybrid=(self.arms[i] if self.arms else self.default)==MODE
        else:
            for g in games:
                if g.hybrid:g.arm2='both' if w<=7 else 'shop'
        return super().wave(games,w,learn)
    def menus(self,games,learn):
        for g in games:
            if g.hybrid:g.arm2='shop'
        return super().menus(games,learn)

def pins():
    paths=[D/k for k in ('sling.py','improve.py','holdout.py','plots.py')]
    paths+=[DEV/'summary.json',DEV/'manifest.json',STATE,dx.lib.DLL,dx.lib.OUT/'pins.json',
            dx.HERE/'dexguide.py',dx.HERE/'dex_trial.py',BASELINE/'manifest.json']
    return {**a.pins(),**{str(p.relative_to(ROOT.parent)):sha(p) for p in paths}}

def learn(net,opt,data):
    move,shop=data
    x,prev,act,future=move
    with torch.no_grad():
        # De-bias the short event credit using the pre-update forecasts.
        # Learn per sampled action only, never invent unobserved outcomes.
        targets=[]
        for xx,i,events in zip(x.split(1024),act.split(1024),future.split(1024)):
            raw,harm,kills,loot=net.combat(xx)
            def chosen(v):return v.gather(1,i[:,None]).squeeze(1).sigmoid()
            hurt=(events[:,0]>0).float()
            advantage=(1.25*(chosen(harm)-hurt)+
                       .38*((events[:,1]/10).clamp_max(1)-chosen(kills))+
                       .24*((events[:,2]/10).clamp_max(1)-chosen(loot))).clamp(-1.,.55)
            targets.append(raw.scatter_add(1,i[:,None],-advantage[:,None]))
        err=float((net.cost(x[:512])-prev[:512]).abs().max())
        assert err<.003,err
        sx,mask,y,_,old=shop
        pred=net.shop(sx[:128],mask[:128])
        shop_err=float((pred-old[:128]).masked_fill(mask[:128],0).abs().max())
        assert shop_err<.003,shop_err
    move=[x,torch.cat(targets),act,future]
    nm,ns=len(act),len(y)
    logs=[];grad=None
    for epoch in range(3):
        batches=torch.randperm(nm,device='cuda').split(512)
        assert ns>=len(batches)
        for i,jj in zip(batches,torch.randperm(ns,device='cuda').tensor_split(len(batches))):
            opt.zero_grad(set_to_none=True)
            loss,total=losses(net,[t[i] for t in move],[t[jj] for t in shop])
            if grad is None:
                grad=gradient_check(net,loss)
                print('Backbone gradient norms:',grad,flush=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();logs.append(loss.detach())
        print('Epoch',epoch+1,'/3',dict(zip(TASKS,torch.stack(logs[-len(batches):]).mean(0).tolist())),flush=True)
    return dict(updates=len(logs),moves=nm,shops=ns,grad=grad,replay=err,shop_replay=shop_err,loss=torch.stack(logs).mean(0).tolist())

def train():
    init()
    RUN.mkdir(exist_ok=False)
    assert sha(D/'sling.py')==r.read(DEV/'manifest.json')['script']
    initial=r.weights(STATE)
    net=Network().eval().cuda()
    transfer({'network':net},initial)
    ids=list(range(TRAIN,TRAIN+N))
    meta=dict(params=net.counts(),parent=SHA,pins=pins(),mode=MODE,train=TRAIN,validation=VAL,test=TEST,
         tasks=TASKS,optimizer='fresh AdamW',epochs=3,lr=6e-5,campaigns=N,mpc=False,fallback=False,
         method='Slingshot six-task adaptation with action-specific credit relative to frozen forecasts')
    r.save(RUN/'manifest.json',meta)
    print('SICK + SLINGSHOT | MTL 2.42M | D5 |',N,'training campaigns | mode',MODE,'| no MPC or fallback',flush=True)
    start=time.monotonic()
    e=Engine(N);e.default=MODE;transfer(e.parts,initial)
    try:
        before=e.count()
        games=e.play(ids,'SLING TRAIN',True,until=21)
        rows=audit(e,games,before)
        assert [g.seed for g in games]==ids and all(g.outcome in ('death','timer_clear','boss_clear') and len(g.log)<=20 for g in games)
        stats=summary(rows);data=arrays(games)
        graph=float(e.max_delta)
    finally:e.close()
    dest=RUN/'batch-01';dest.mkdir()
    r.save(dest/'episodes.json',rows)
    print('Training |',stats['policy_calls'],'active | wins',stats['wins'],'/',N,'| W6 W9 W11 W17',*[stats[t] for t in ('w6','w9','w11','w17')],'| damage incl drain',stats['mean_damage'],flush=True)
    if (RUN/'STOP').exists():return
    opt=torch.optim.AdamW(net.parameters(),lr=meta['lr'],weight_decay=.005)
    result=learn(net,opt,data)
    weights=snapshot(net)
    delta={name:math.sqrt(sum(float((weights[k]-initial['network'][k]).square().sum()) for k in weights if k.startswith(name+'.'))) for name,_ in net.named_children()}
    assert all(math.isfinite(v) and v>0 for v in delta.values())
    torch.save(dict(network=weights),dest/'joint.pt')
    torch.save(dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),dest/'optimizer.pt')
    assert all(torch.equal(v,weights[k]) for k,v in r.weights(dest/'joint.pt')['network'].items())
    ck=dict(batch=1,checkpoint=dest.name,steps=stats['policy_calls'],campaigns=N,wins=stats['wins'],shop_calls=stats['shop_calls'],
        updates=result['updates'],train=result,metrics=stats,delta=delta,seeds=ids,max_delta=graph,
        hash=sha(dest/'joint.pt'),optimizer_hash=sha(dest/'optimizer.pt'),elapsed=time.monotonic()-start,
        mpc=False,fallback=False)
    assert pins()==meta['pins']
    r.save(dest/'checkpoint.json',ck)
    r.save(RUN/'training.json',[ck])
    print('Verified checkpoint',ck['hash'],'|',ck['updates'],'updates |',ck['shop_calls'],'shops',flush=True)

def compare():
    ids=list(range(95010001,95010065))
    ck,=r.read(RUN/'training.json')
    path=RUN/'batch-01/joint.pt'
    assert sha(path)==ck['hash']
    OUT.mkdir(exist_ok=False)
    r.save(OUT/'manifest.json',dict(seeds=ids,checkpoint=ck['hash'],parent=SHA,mpc=False,fallback=False,updates=0))
    e=Engine(128)
    results={};data={}
    try:
        for trained in (False,True):
            if (RUN/'STOP').exists():return
            transfer(e.parts,r.weights(path if trained else STATE))
            arms=['specialist'] if trained else ['prior','revised']
            e.arms=[('prior' if arm=='prior' else MODE) for arm in arms for _ in ids]
            start=e.count()
            games=e.play(ids*len(arms),'FROZEN '+','.join(arms),False)
            rows=audit(e,games,start)
            for i,key in enumerate(arms):
                z=rows[i*64:(i+1)*64]
                assert [q['seed'] for q in z]==ids
                data[key]=z;r.save(OUT/(key+'.json'),z)
                q=results[key]=summary(z)
                print(key,'W6/W9/W11/W17/wins/mean wave',*[q[k] for k in ('w6','w9','w11','w17','wins','mean_wave')],flush=True)
    finally:e.close()
    for key in ['prior','revised']:
        pairs={}
        for name,w in [('wins',20),('w6',6),('w9',9),('w11',11),('w17',17)]:
            def ok(z):return z['outcome']!='death' if w==20 else z['wave']>w
            diff=[int(ok(y))-int(ok(x)) for x,y in zip(data[key],data['specialist'])]
            plus=diff.count(1);minus=diff.count(-1);n=plus+minus
            pairs[name]=dict(gained=plus,lost=minus,p=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n))
        results['vs_'+key]=pairs
    r.save(OUT/'summary.json',dict(**results,checkpoint=ck['hash']))
    print('Paired comparisons complete. No deployment.',flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['--specialize']
    train()
    if (RUN/'training.json').exists():compare()
