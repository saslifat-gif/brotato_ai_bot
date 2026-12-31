"""Offline Sick SMG joint continuation. Never imported by the live game."""
from trial import (API,DLL,D,OUT,ROOT,MODEL,MAN,sha,install,tests,Lanes,style,r,m,batch,rules,new,native,
                   ct,torch,np,Path,Counter,mean,sys,time)
from concurrent.futures import ThreadPoolExecutor
import math
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
TRAIN,VAL,TEST,SMOKE=92610001,92710001,92810001,92910001
RUN=ROOT/'runs/sick11-smg10-92610001'
VALID=ROOT/'runs/sick11-validation-92710001'
GOAL=10_000_000
RATES=dict(temporal=9e-6,jepa=9e-6,refiner=9e-6,shop=4e-5)
EPOCHS=2
BASE=ROOT/'runs/sick-smg-91610001/manifest.json'
POLICY=ROOT/'target/policy8841/policy.dll'
def pins():
    paths=[D/k for k in ('trial.py','sustainable.py','joint10.py','evaluate10.py','charts10.py')]
    prev=D.parent/'sick'
    paths += [p for p in prev.iterdir() if p.suffix in ('.h','.cpp','.inc')]
    paths += [D.parent/'cadence51'/k for k in ('motion_model.py','events.py')]
    paths += [r.CODE/k for k in ('batch.py','native.py','gear.py','runner.py','common_arena/economy.py','common_arena/campaign.py')]
    paths += [Path(r.shop.__file__),m.FOLDER/'market.py',m.FOLDER/'catalog.json',DLL,OUT/'pins.json',
              POLICY,D.parent/'policy_only.py',ROOT/'target/cadence9101/motion.json',BASE,MODEL/'trained/trained.json']
    paths += [MODEL/'trained'/k for k in MAN['hashes']]
    return {str(p.resolve().relative_to(ROOT.parent)):sha(p) for p in paths}

def init():
    meta=r.read(BASE)
    assert meta['models']==MAN['hashes'] and meta['callback']==sha(POLICY)
    assert sha(DLL)=='21965f3f0393d901240f220253584bc2587d672071aac03b3bc01284bb33e81e'
    source=r.read(ROOT/'target/sick9161/pins.json')
    assert all(sha(D.parent/'sick'/k)==v for k,v in source['src'].items()) and meta['dll']==source['dll']
    assert len({*range(TRAIN,TRAIN+50000),*range(VAL,VAL+256),*range(TEST,TEST+1000),*range(SMOKE,SMOKE+16)})==51272
    assert max(MAN['train_seeds']+meta['ids'])<TRAIN
    install();tests()
    assert torch.cuda.is_available() and not torch.backends.mha.get_fastpath_enabled()
    batch.native=API
    assert native.native is m.lib is API
    torch.manual_seed(TRAIN)

def load():
    r.D=MODEL
    movement,shop,parts=r.policies(True)
    for module in parts.values():module.eval().cuda().requires_grad_(False)
    assert set(parts)==set(RATES)
    sizes={k:sum(x.numel() for x in net.parameters()) for k,net in parts.items()}
    assert sizes==r.read(BASE)['params']
    return movement,shop,parts

def state(parts):
    return {k:{n:v.detach().cpu().clone() for n,v in net.state_dict().items()} for k,net in parts.items()}

def transfer(parts,data):
    assert set(parts)==set(data)
    for k,net in parts.items():
        ptrs=[p.data_ptr() for p in net.parameters()]
        net.load_state_dict(data[k],strict=True)
        assert ptrs==[p.data_ptr() for p in net.parameters()]
        assert all(torch.equal(v.cpu(),data[k][name]) for name,v in net.state_dict().items())

class Worker(Lanes):
    def start(self,i,battle):
        g=battle.owner
        assert g.battle is battle
        Lanes.start(self,i,g)
        del battle.owner

class Engine(batch.Batch):
    def __init__(self,n,workers=4):
        movement,self.shop,self.parts=load()
        self.models={'sick':movement}
        self.n=n;self.workers=min(n,workers)
        with torch.no_grad():self.gpu=batch.GPU(self.models,n)
        self.lanes=[Worker(math.ceil(n/self.workers),i) for i in range(self.workers)]
        self.pool=ThreadPoolExecutor(max_workers=self.workers)
        self.sizes=[];self.timing=np.zeros(4);self.override=0;self.max_delta=0
        self.menu_calls=0
    def guide(self,games,w,obs,adj):
        # Replace the rigid 25-point orbit on pressure waves. Use the
        # public hazard packet to penalize closing lanes and pinned corners.
        guarded=np.array([int(w>=11 and g.arm in ('dodge','both')) for g in games],np.int32)
        reactive=(1.8,2.2,8.,4.,1.,.65)
        cfg=np.asarray([reactive if k else style(w) for k in guarded],'d')
        def steer(lane,a,k):
            API.steer11(lane.ptr,k,adj.ctypes.data+36*a,cfg.ctypes.data+48*a,obs.ctypes.data+4*a*native.WIDTH,guarded.ctypes.data+4*a)
        return steer
    def count(self):return sum(l.live.policy_calls() for l in self.lanes)
    @torch.no_grad()
    def wave(self,games,w,learn):
        before=self.count()
        for g in games:g.battle.owner=g
        rows,samples=self.combat(games,w,training=learn)
        steps=sum(int(x['ticks']) for x in rows)
        assert steps==self.count()-before==sum(self.sizes) and self.override==0
        self.sizes.clear()
        for g,row,sample in zip(games,rows,samples):
            b=g.battle
            g.log.append(dict(wave=w,tiers=[t+1 for _,t in g.build.weapons],
                stats={k:b.stats[k] for k in rules.STATS},
                **{k:int(row[k]) for k in ('ticks','status','kills','damage','income','hp','bank','beard_shots','secondary_hits','leech_hp','drain_hp')}))
            if learn and sample:
                # Every other sampled movement, retain the original per-lane offset.
                x,h,near,base,raw,adjusted,action,wave,t,kills,_=sample
                idx=slice(None,None,2)
                z=torch.cat([x[idx],h[idx].flatten(1),near[idx],base[idx]],1)
                credit=(torch.cat([kills[2:],kills[-2:]])-kills).clamp(0,5)
                g.moves.append([z,raw[idx].clone(),adjusted[idx].clone(),action[idx].clone(),wave[idx].clone(),credit[idx].clone()])
            m.complete(g,row)
        return steps
    @torch.no_grad()
    def menus(self,games,learn):
        while True:
            todo=[g for g in games if g.phase not in ('done','combat')]
            if not todo:return
            x=np.zeros((len(todo),6,100),'f');mask=np.ones((len(todo),6),bool)
            choices=[]
            for i,g in enumerate(todo):
                ids,features=m.old_offers(g.menu)
                choices.append(ids);x[i,:len(ids)]=features;mask[i,:len(ids)]=False
            pred=self.shop(torch.from_numpy(x).cuda(),torch.from_numpy(mask).cuda()).cpu().numpy()
            assert np.isfinite(pred).all()
            self.menu_calls+=len(todo)
            for i,g in enumerate(todo):
                menu=g.menu;ids=choices[i]
                options=ids;scores=pred[i].copy()
                # The legacy upgrade reroll is an external legal rule, not a masked network label.
                if menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
                    options=ids+[4];scores[len(ids)]=0
                choice=rules.choose(menu,options,scores[:len(options)],g.arm in ('shop','both'))
                assert choice in options and menu.mask()[choice]
                if choice<4 and menu.cards[choice]['kind']=='item':
                    k=menu.cards[choice]['id']
                    assert m.ITEMS[k]['unlocked'] and k not in rules.AVOID
                if learn and len(ids)>1 and choice in ids:
                    g.trades.append((torch.from_numpy(x[i].copy()),torch.from_numpy(mask[i].copy()),
                         ids.index(choice),menu.wave,torch.from_numpy(pred[i].copy())))
                assert g.step(choice)==0
                g.menu_calls+=1
                assert g.menu_calls<2000
    def play(self,seeds,label,learn=False,offset=0,until=20,arms=None):
        games=[new(s,a) for s,a in zip(seeds,arms or ['both']*len(seeds))]
        assert len(games)==len(seeds) and (not learn or arms is None)
        for g in games:g.trades=[]
        before=self.count();self.menu_calls=0
        steps=0
        for w in range(1,until+1):
            active=[g for g in games if g.phase!='done']
            if not active:break
            steps+=self.wave(active,w,learn)
            self.menus(active,learn)
            if w in (1,4,6,9,11,14,17,19,20) or w==until:
                passed=sum(g.log[-1]['status']!=1 for g in active)
                dmg=sum(z['damage'] for g in games for z in g.log)/len(games)
                progress=f'{offset+steps:,}/{GOAL:,} ({(offset+steps)/GOAL:.1%})' if learn and until==20 else f'{steps:,} offline steps'
                print(f'{label} W{w:02} cleared {passed}/{len(games)} | {progress} | damage incl drain {dmg:.1f}',flush=True)
        assert steps==self.count()-before==sum(z['ticks'] for g in games for z in g.log)
        assert self.menu_calls==sum(g.menu_calls for g in games)
        if until==20:assert all(g.outcome in ('timer_clear','boss_clear','death') for g in games)
        if not learn:assert not any(g.moves or g.trades for g in games)
        return games

def record(g):
    return dict(seed=g.seed,outcome=g.outcome,wave=len(g.log),waves=g.log,events=g.events,items=g.build.items,
        shop_calls=g.menu_calls,**{k:sum(w[k] for w in g.log) for k in ('ticks','damage','income','kills','drain_hp','leech_hp','beard_shots','secondary_hits')})

def metrics(rows):
    n=len(rows);win=sum(x['outcome']!='death' for x in rows)
    w11=sum(x['wave']>11 for x in rows);w17=sum(x['wave']>17 for x in rows)
    w6=sum(x['wave']>6 for x in rows);w9=sum(x['wave']>9 for x in rows)
    count=sum(x['ticks'] for x in rows)
    return dict(n=n,wins=win,win_rate=win/n,boss=sum(x['outcome']=='boss_clear' for x in rows),
        timer=sum(x['outcome']=='timer_clear' for x in rows),mean_wave=mean(x['wave'] for x in rows),
        w6=w6,w9=w9,w11=w11,w17=w17,w6_survival=w6/n,w9_survival=w9/n,policy_calls=count,
        damage_per_minute=sum(x['damage'] for x in rows)*1440/count,mpc_calls=0,shop_calls=sum(x['shop_calls'] for x in rows),
        **{'mean_'+k:mean(x[k] for x in rows) for k in ('damage','income','kills','drain_hp','leech_hp')})

def arrays(games):
    moves=[];shops=[]
    for g in games:
        won=g.outcome in ('timer_clear','boss_clear')
        value=1.6 if won else .33+.035*len(g.log)
        for x,raw,adj,act,w,kills in g.moves:
            weight=value*(1+.12*kills)
            if not won:weight*=torch.where(w==len(g.log),.08,.55)
            moves.append([x,raw,adj,act,weight])
        g.moves.clear()
        if g.trades:
            x,mask,y,w,prev=r.pack(g.trades)
            assert not mask.gather(1,y[:,None]).any()
            weight=torch.full((len(y),),value)
            if not won:weight*=torch.where(w>=len(g.log)-2,.2,.7)
            shops.append([x,mask,y,weight,prev])
        g.trades.clear()
    assert moves and shops
    return [[torch.cat(group).cuda() for group in zip(*data)] for data in (moves,shops)]

def losses(movement,shop,move,trade):
    x,prev,adj,action,weight=move
    offers,mask,y,value,shop_prev=trade
    cost=batch.cost(movement,x)
    old=x[:,1360:1369]-adj
    logits=old+prev-cost
    kl=F.kl_div(logits.log_softmax(-1),old.softmax(-1),reduction='batchmean')
    lm=(F.cross_entropy(logits,action,reduction='none')*weight).sum()/weight.sum()
    pred=shop(offers,mask)
    ls=(F.cross_entropy(pred,y,reduction='none')*value).sum()/value.sum()
    loss=lm+1.5*kl+.45*ls
    delta=torch.maximum((cost-prev).abs().max(),(pred-shop_prev).abs().max())
    return loss,torch.stack([lm,ls,kl]).detach(),delta.detach()

def gradients(parts):
    return {k:math.sqrt(sum(p.grad.square().sum().item() for p in net.parameters() if p.grad is not None)) for k,net in parts.items()}

def optimize(model,opt,games):
    movement,shop,parts=model
    move,trade=arrays(games)
    nm,ns=len(move[0]),len(trade[0]);logs=[]
    for epoch in range(EPOCHS):
        ii=torch.randperm(nm,device='cuda').split(512)
        assert ns>=len(ii)
        for i,j in zip(ii,torch.randperm(ns,device='cuda').tensor_split(len(ii))):
            opt.zero_grad(set_to_none=True)
            loss,stats,err=losses(movement,shop,[z[i] for z in move],[z[j] for z in trade])
            if not logs:
                replay=float(err)
                assert replay<.003,('cost replay',replay)
            loss.backward()
            clip_grad_norm_([p for v in parts.values() for p in v.parameters()],.6,error_if_nonfinite=True)
            if not logs:
                grad=gradients(parts)
                assert all(math.isfinite(v) and v>0 for v in grad.values()),grad
            opt.step();logs.append(stats)
        print('Epoch',epoch+1,'movement/shop/KL',torch.stack(logs[-len(ii):]).mean(0).tolist(),flush=True)
    return dict(updates=len(logs),moves=nm,shops=ns,grad=grad,replay=replay,loss=torch.stack(logs).mean(0).tolist())

def learning():
    model=load()
    for net in model[2].values():net.requires_grad_(True)
    return model

def check():
    init()
    e=Engine(12)
    try:
        games=e.play(range(SMOKE,SMOKE+12),'CHECK',True,until=3)
        move,trade=arrays(games)
        movement,shop,parts=learning()
        loss,_,err=losses(movement,shop,move,trade)
        loss.backward();grad=gradients(parts)
        assert err.item()<.003 and all(math.isfinite(v) and v>0 for v in grad.values()),(err,grad)
        print('No optimizer | replay',err.item(),'gradients',grad,len(move[0]),len(trade[0]),'MPC 0')
    finally:e.close()

def train():
    RUN.mkdir(exist_ok=False)
    print('SICK + SIX SMGs | D5 | 10M additional combat decisions | training only | no MPC / fallback')
    init()
    model=learning();parts=model[2];initial=state(parts)
    opt=torch.optim.AdamW([dict(params=list(net.parameters()),lr=RATES[k]) for k,net in parts.items()],weight_decay=.002)
    e=Engine(128);transfer(e.parts,initial)
    meta=dict(pins=pins(),parent=MAN['hashes'],params=r.read(BASE)['params'],goal=GOAL,seed=TRAIN,validation=VAL,test=TEST,
        optimizer='fresh AdamW',method='outcome-weighted movement and legal guide shopping imitation + KL',
        rates=RATES,epochs=EPOCHS,mpc=False,fallback=False,build=rules.URL)
    r.save(RUN/'manifest.json',meta)
    print('Verified Sick models:',meta['parent'],'|',torch.cuda.get_device_name(0))
    start=time.monotonic()
    steps=updates=count=wins=shop_calls=mov=trades=0;history=[]
    try:
        while steps<GOAL:
            if (RUN/'STOP').exists():print('STOP at completed batch boundary');return
            k=len(history)+1
            n=32 if not steps else min(128,max(12,math.ceil((GOAL-steps)*count/steps)))
            ids=list(range(TRAIN+count,TRAIN+count+n))
            assert ids[-1]<TRAIN+50000
            print(f'Batch {k:02} | {steps:,}/{GOAL:,} training steps | {wins}/{count} training clears',flush=True)
            games=e.play(ids,f'TRAIN {k:02}',True,steps)
            rows=list(map(record,games));stats=metrics(rows)
            dest=RUN/f'batch-{k:02}';dest.mkdir()
            r.save(dest/'episodes.json',rows)
            learn=optimize(model,opt,games)
            steps+=stats['policy_calls'];wins+=stats['wins'];count+=n;shop_calls+=stats['shop_calls']
            updates+=learn['updates'];mov+=learn['moves'];trades+=learn['shops']
            data=state(parts)
            delta={k:math.sqrt(sum(float((data[k][name]-initial[k][name]).square().sum()) for name,_ in net.named_parameters())) for k,net in parts.items()}
            assert all(math.isfinite(v) and v>0 for v in delta.values())
            torch.save(data,dest/'joint.pt')
            torch.save(dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),dest/'optimizer.pt')
            loaded=r.weights(dest/'joint.pt')
            assert all(torch.equal(t,loaded[k][key]) for k,net in data.items() for key,t in net.items())
            transfer(e.parts,loaded)
            info=dict(batch=k,checkpoint=dest.name,steps=steps,campaigns=count,wins=wins,updates=updates,shop_calls=shop_calls,
                samples=mov,shop_samples=trades,train=learn,seeds=ids,metrics=stats,delta=delta,goal=GOAL,
                hash=sha(dest/'joint.pt'),optimizer_hash=sha(dest/'optimizer.pt'),elapsed=time.monotonic()-start,
                mpc=False,fallback=False,max_delta=float(e.max_delta))
            r.save(dest/'checkpoint.json',info)
            history.append(info)
            r.save(RUN/'progress.json',dict(phase='done' if steps>=GOAL else 'training',**info))
            print(f"CHECKPOINT {k:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | batch wins {stats['wins']}/{n} | W6 {stats['w6']}/{n} W9 {stats['w9']}/{n} W11 {stats['w11']}/{n} W17 {stats['w17']}/{n} | wave {stats['mean_wave']:.2f} | damage {stats['mean_damage']:.1f} | income {stats['mean_income']:.1f}")
            print('Verified changes',delta,'|',updates,'updates |',round(steps/info['elapsed']),'steps/s | SHA256',info['hash'],flush=True)
    finally:e.close()
    assert [s for q in history for s in q['seeds']]==list(range(TRAIN,TRAIN+count))
    assert steps==sum(q['metrics']['policy_calls'] for q in history) and pins()==meta['pins']
    r.save(RUN/'training.json',history)
    print(f'Training complete | {steps:,} decisions | {wins}/{count} training wins | {updates} updates | {shop_calls} shop calls | independent validation next, no deployment.')
if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    elif sys.argv[1:]==['--train']:train()
    else:raise SystemExit('Use --check or --train')
