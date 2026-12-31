"""Isolated Loud D5 SMG campaign: supplied 22-action market + Rust combat."""
import hashlib, importlib.util, json, math, sys, time
from copy import deepcopy
from contextlib import ExitStack
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace as NS

import gpu_speed as g
from gpu_speed import torch, np, HERE, Wave

SUPPLIED = HERE/'shop4'
sys.path.insert(0,str(SUPPLIED))
import policy_v4 as pv
spec = importlib.util.spec_from_file_location('common_arena.shop4economy',SUPPLIED/'common_arena/economy.py')
economy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(economy)
TRAIN, TEST = 82310001, 82320001
NAMES = ('temporal.pt','jepa.pt','refiner.pt','shop-v4.pt')
OUT = HERE/'runs/v4-e2e-82310001'
clock = time.perf_counter

def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,allow_nan=False,indent=1)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(nets,folder,hashes):
    for name,net in zip(NAMES,nets):
        path=folder/name
        if sha(path)!=hashes[name]:
            raise RuntimeError('Checkpoint mismatch: '+name)
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)

def new_game(seed):
    b=economy.Build(7)
    assert b.character=='character_loud' and b.weapons==[('weapon_slingshot',0)]
    b.danger=5
    b.weapons=[('weapon_smg',0)]
    return NS(build=b,seed=seed,gen=torch.Generator().manual_seed(seed*17+1),
              waves=[],events=[],moves=[],trades=[])

def opening(b):
    s=b.effective()
    s['hp_cap']=b.hp_cap
    s['blood_donation']=s['lose_hp_per_second']
    s['remove_speed']=5*b.items['item_ugly_tooth']
    if b.items['item_sharp_bullet']:
        s['piercing']=max(s['piercing'],1)
        s['piercing_damage']=-20
    start=max(1,min(b.hp,round(b.hp*(1+b.stats.pop('hp_start_next_wave',0)/100))))
    return dict(stats=s,weapons=b.guns(),cash=b.cash,bank=b.bank,level=b.level,xp=b.xp,hp=start)

@torch.inference_mode()
def wave(games,w,engine,owners,train):
    n=len(games)
    ticks=round(g.read_profile[str(w)]['map'][2]*24)
    draws=g.samples([x.seed for x in games],w,ticks)
    engine.rows.fill(0)
    engine.campaign=True
    collect=train and w!=17
    if collect:
        engine.samples=np.empty(((ticks+7)//8,len(engine.rows),1392),'f')
    done=np.zeros(n,'i')
    with ExitStack() as stack:
        envs=[stack.enter_context(Wave(x.seed,w,**opening(x.build))) for x in games]
        calls,batches=g.threaded(engine,envs,done,draws,owners)
        rows=[e.result() for e in envs]
    assert done.all() and calls==sum(r['ticks'] for r in rows)
    for i,(x,r) in enumerate(zip(games,rows)):
        b=x.build
        r.update(start_max_hp=b.hp,inventory=list(b.weapons),specialist=w==17)
        x.waves.append(r)
        if collect:
            data=engine.samples[:(int(r['ticks'])+7)//8,i].copy()
            assert np.isfinite(data).all() and (data[:,1369]==0).all()
            x.moves.append((w,data))
        if r['outcome']=='death' or w==20:
            continue
        old=b.level
        b.cash,b.bank,b.level,b.xp=int(r['cash']),int(r['bank']),int(r['level']),r['xp']
        for _ in range(b.level-old):
            b.stats.update(b.per_level)
            b.stats['max_hp']+=1
        b.harvest()
        x.menu=economy.Market(b,w,x.seed,b.level-old,int(r['crates']))
    if collect:
        del engine.samples
    return calls,batches

@torch.inference_mode()
def shop(games,net,mode):
    pending=list(games)
    while pending:
        n=len(pending)
        v3=mode=='v3'
        size,width=(6,100) if v3 else (22,pv.WIDTH)
        obs=torch.zeros(n,size,width)
        mask=torch.ones(n,size,dtype=torch.bool)
        prior=torch.zeros(n,size)
        options=[]
        for i,x in enumerate(pending):
            m=x.menu
            if len(m.events)>150:
                raise RuntimeError(('Shop loop',m.wave,x.seed))
            if v3:
                ids,features=g.run.r.offers(m)
            else:
                ids,features,values=pv.encode(m)
                assert ids==[k for k,ok in enumerate(m.mask()) if ok]
                prior[i,:len(ids)] = torch.tensor(values)
            options.append(ids)
            obs[i,:len(ids)] = torch.tensor(features,dtype=torch.float32)
            mask[i,:len(ids)] = False
        scores=net(obs.cuda(),mask.cuda()).cpu()
        if not v3:
            scores=pv.blend(scores,prior,mask)
        assert torch.isfinite(scores).all()
        for i,x in enumerate(pending):
            m=x.menu
            ids=options[i]
            if v3:
                values=scores[i,:len(ids)].tolist()
                if m.phase=='upgrade' and m.mask()[4] and m.paid<4:
                    ids.append(4)
                    values.append(0.)
                action=g.run.rank(m,ids,values,'burst')
            elif mode=='train':
                pick=int(torch.multinomial(scores[i].softmax(0),1,generator=x.gen))
                action=ids[pick]
                if len(ids)>1:
                    x.trades.append((obs[i].clone(),mask[i].clone(),prior[i].clone(),pick,scores[i].clone(),m.wave))
            else:
                action=ids[int(scores[i].argmax())]
            if action not in ids or not m.mask()[action]:
                raise ValueError('Illegal shop action')
            m.act(action)
            assert x.build.cash>=0
            x.events.append(m.events[-1])
        pending=[x for x in pending if x.menu.phase!='done']

def campaign(mode,n,models,special,owners):
    train=mode=='train'
    first=TRAIN if train else TEST
    folder=OUT/mode
    folder.mkdir()
    games=[new_game(seed) for seed in range(first,first+n)]
    active=list(games)
    start=clock()
    with torch.inference_mode():
        base=g.Engine(models[:3],n,True)
        w17=g.Engine(special,n,True)
    print(f'\n{mode.upper()}  |  {n} fresh campaigns  |  waves 1-20  |  no retries')
    calls=batches=0
    for w in range(1,21):
        if not active:break
        a,b=wave(active,w,w17 if w==17 else base,owners,train)
        calls+=a
        batches+=b
        active=[x for x in active if x.waves[-1]['outcome']!='death']
        if w<20 and active:
            shop(active,models[-1],mode)
        print(f'{mode:10s} W{w:02d} cleared {len(active):3d}/{n}  ({100*len(active)/n:5.1f}%)  '
              f'moves {calls:9,d}  shop {sum(len(x.events) for x in games):6,d}  {clock()-start:5.1f}s')
    records=[]
    for x in games:
        r=x.waves[-1]
        assert r['status']==1 or r['wave']==20
        rec=dict(seed=x.seed,wave=r['wave'],outcome=r['outcome'],win=r['outcome']!='death',
            damage=sum(q['damage'] for q in x.waves),income=sum(q['income'] for q in x.waves),
            steps=sum(int(q['ticks']) for q in x.waves),shop=len(x.events),actions=Counter(e['role'] for e in x.events))
        x.record=rec
        records.append(rec)
        save(folder/f'{x.seed}.json',dict(record=rec,waves=x.waves,events=x.events))
    assert calls==sum(q['steps'] for q in records)
    report=dict(mode=mode,count=n,clears=sum(q['win'] for q in records),
        bosses=sum(q['outcome']=='boss_clear' for q in records),mean_wave=mean(q['wave'] for q in records),
        deaths=Counter(q['wave'] for q in records if not q['win']),
        damage=mean(q['damage'] for q in records),income=mean(q['income'] for q in records),
        seconds=clock()-start,calls=calls,batches=batches,shop_calls=sum(q['shop'] for q in records),
        specialist_calls=sum(int(q['ticks']) for x in games for q in x.waves if q['wave']==17),
        actions=sum((q['actions'] for q in records),Counter()),records=records)
    save(folder/'results.json',report)
    print(f"{mode.upper()} FINAL: {report['clears']}/{n} wins | boss kills {report['bosses']} | mean wave {report['mean_wave']:.2f}")
    return games,report

def normalize(waves,scores):
    a=scores.clone()
    for w in waves.unique():
        ix=waves==w
        y=scores[ix]
        a[ix]=(y-y.mean())/y.std(unbiased=False).clamp_min(.4)
    return a.clamp(-3,3)

def prepare(games):
    moves=[]; trades=[]; future=[]
    for x in games:
        r=x.record
        value=2*r['win']+.08*r['wave']+.2*(r['outcome']=='boss_clear')-.001*r['damage']
        for w,data in x.moves:
            assert w!=17
            delta=np.zeros((len(data),2),'f')
            delta[:-2]=data[2:,1390:]-data[:-2,1390:]
            target=value-.04*delta[:,0]+.03*delta[:,1].clip(0,6)
            moves.append((data,np.full(len(data),w),target))
        for trade in x.trades:
            trades.append(trade)
            future.append(value-.004*x.waves[trade[-1]]['damage'])
    rows,w,target=[torch.from_numpy(np.concatenate(q)) for q in zip(*moves)]
    obs,pad,prior,act,old,sw=g.run.r.pack(trades)
    assert not pad.gather(1,act[:,None]).any()
    return rows,normalize(w,target),[obs,pad,prior,act,old,normalize(sw,torch.tensor(future))]

def loss(new,old,act,adv):
    a=old.log_softmax(1)
    b=new.log_softmax(1)
    ratio=(b-a).gather(1,act[:,None]).flatten().clamp(-6,6).exp()
    kl=(a.exp()*(a-b)).sum(1).mean()
    return -torch.minimum(ratio*adv,ratio.clamp(.88,1.12)*adv).mean()+.3*kl,kl

def learn(games,models):
    start=clock()
    rows,adv,menus=prepare(games)
    for x in games:
        x.moves.clear()
        x.trades.clear()
    print('PPO training samples: movement',len(rows),'shop',len(menus[0]))
    init=[[a.detach().clone() for a in net.parameters()] for net in models]
    for net in models:
        net.requires_grad_(True)
    params=[q for m in models for q in m.parameters()]
    opt=torch.optim.AdamW([dict(params=list(m.parameters()),lr=3e-5 if i==3 else 4e-6)
                           for i,m in enumerate(models)],weight_decay=0.,fused=True)
    history=[]
    for epoch in range(3):
        batches=torch.randperm(len(rows)).split(768)
        metrics=[]
        for i,j in zip(batches,torch.randperm(len(menus[0])).tensor_split(len(batches))):
            r=rows[i].cuda()
            obs,pad,prior,y,old,val=[x[j].cuda() for x in menus]
            raw=g.cost(models[:3],r[:,:1370])
            now=pv.blend(models[-1](obs,pad),prior,pad)
            if epoch==0 and not metrics:
                err=[(raw-r[:,1370:1379]).abs().max().item(),(now-old).abs().max().item()]
                print('Replay error (motion, shop):',err)
                if not max(err)<.01:raise RuntimeError('Replay error')
            before=r[:,1360:1369]-r[:,1379:1388]
            lm,km=loss(before+r[:,1370:1379]-raw,before,r[:,1388].long(),adv[i].cuda())
            ls,ks=loss(now,old,y,val)
            opt.zero_grad(set_to_none=True)
            (lm+ls).backward()
            torch.nn.utils.clip_grad_norm_(params,.7,error_if_nonfinite=True)
            opt.step()
            metrics.append(torch.stack((lm,ls,km,ks)).detach())
        history.append(torch.stack(metrics).mean(0).tolist())
        print(f'Epoch {epoch+1}/3 | movement KL {history[-1][2]:.6f} | shop KL {history[-1][3]:.6f}')
    folder=OUT/'candidate'
    folder.mkdir()
    changes={}
    for name,net,prev in zip(NAMES,models,init):
        net.requires_grad_(False)
        changes[name]=sum((p-q).square().sum().item() for p,q in zip(net.parameters(),prev))**.5
        assert math.isfinite(changes[name]) and changes[name]>0
        torch.save(net.state_dict(),folder/name)
    hashes={f:sha(folder/f) for f in NAMES}
    load(models,folder,hashes)
    meta=dict(steps=len(batches)*3,examples=len(rows),trades=len(menus[0]),history=history,
              seconds=clock()-start,replay=err,hashes=hashes,changes=changes)
    save(folder/'training.json',meta)
    return meta

def main():
    OUT.mkdir(exist_ok=False)
    print('Loud + SMG | D5 | Rust wave 1-20 | v4 joint training and held-out evaluation')
    start=clock()
    torch.manual_seed(82310)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pins=g.run.check()
    src=SUPPLIED/'trained'
    meta=g.read(src/'trained.json')
    assert meta['parent']==g.move.pins() and pv.WIDTH==134 and economy.ACTIONS==22
    assert set(meta['train_seeds']).isdisjoint(range(TRAIN,TEST+64))
    g.read_profile=g.read(HERE/'profile.json')['waves']
    m=g.move.Movement()
    parent=g.move.Shop().net
    models=[deepcopy(v) for v in (m.model,m.jepa,m.refiner)]+[pv.make_net(parent)]
    load(models,src,meta['hashes'])
    special=tuple(deepcopy(v).cuda().eval().requires_grad_(False) for v in m.pursuit)
    for net in models:net.cuda().eval().requires_grad_(False)
    counts=[sum(p.numel() for p in net.parameters()) for net in models]
    assert sum(counts[:3])*2<=1536521 and counts[-1]<=1000000 and sum(counts)+sum(counts[:3])<=2536521
    save(OUT/'config.json',dict(pins=pins,v4=meta['hashes'],profile=sha(HERE/'profile.json'),
         arena=sha(Path(g.lib._name)),counts=counts,specialist='w17-71241001 frozen',fallback=False,
         train=[TRAIN,TRAIN+95],test=[TEST,TEST+63],device=torch.cuda.get_device_name()))
    print('V4 loaded:',counts[-1],'shop parameters | 134 features | 22 legal-action slots')
    print('96 training campaigns, 64 unseen paired tests per policy. Frozen W17 specialist.')
    economy.catalog()
    with g.planners(m,pins,12) as owners:
        games,t=campaign('train',96,models,special,owners)
        trained=learn(games,models)
        del games
        _,new=campaign('retrained',64,models,special,owners)
        load(models,src,meta['hashes'])
        _,v4=campaign('supplied',64,models,special,owners)
        original=[p.cuda().eval().requires_grad_(False) for p in (m.model,m.jepa,m.refiner,parent)]
        _,v3=campaign('v3',64,original,special,owners)
    assert g.run.check()==pins
    summary={}
    for name,r in [('v3',v3),('supplied',v4),('retrained',new)]:
        summary[name]={k:v for k,v in r.items() if k!='records'}
    assert all(a['seed']==b['seed']==c['seed'] for a,b,c in zip(v3['records'],v4['records'],new['records']))
    gain=sum(not a['win'] and b['win'] for a,b in zip(v4['records'],new['records']))
    lost=sum(a['win'] and not b['win'] for a,b in zip(v4['records'],new['records']))
    summary.update(gained=gain,lost=lost,seconds=clock()-start)
    save(OUT/'comparison.json',summary)
    print('\nHELD-OUT RUST RESULTS | 64 paired seeds, full campaigns')
    for k in ['v3','supplied','retrained']:
        r=summary[k]
        print(f"{k:10s} {r['clears']:2d}/64 wins | boss clears {r['bosses']:2d} | mean wave {r['mean_wave']:.2f}")
    print(f"Retrained vs supplied v4: {gain} gained, {lost} lost. Offline only. Live setup unchanged.")

if __name__=='__main__':
    main()
