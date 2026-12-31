"""Isolated Ghost Flint campaign training; counts active combat steps, not padding."""
import flint_trial as f
from flint_trial import torch, tune, r, FLINT, D, HERE, digest, Flint
from batch import cost
from collections import Counter
from statistics import mean
from pathlib import Path
import gc, json, math, os, time

F=torch.nn.functional
OUT=HERE/'runs/flint-10m-82810001'
SOURCE=D/'models/loud'
TRAIN,TEST=82810001,82910001
GOAL=10_000_000
CAP=128
clock=time.monotonic
FILES=['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1),encoding='utf8')
    os.replace(tmp,path)

def modules(engine):
    m=engine.models['loud']
    return [m.model,m.jepa,m.refiner,engine.shops['loud']]

def make(seed,learn):
    x=r.Game('loud',seed,learn)
    assert x.build.danger==5 and x.build.weapons==[(FLINT,0)]
    x.mode='search'  # same frozen movement settings as both arms of flint_trial
    x.build.flint_policy='guide'
    x.build.trial_calls=0
    return x

def record(x):
    return dict(seed=x.seed,outcome=x.outcome,wave=len(x.log),shop_calls=x.build.trial_calls,
                **{key:sum(row[key] for row in x.log) for key in ('ticks','kills','damage','bonus','income')},
                waves=x.log)

@torch.no_grad()
def play(engine,games,learn,offset,label):
    active=list(games)
    before=len(engine.sizes)
    steps=0
    for w in range(1,21):
        if not active:break
        rows,samples=engine.combat(active,w,training=learn)
        for x,q,z in zip(active,rows,samples):
            assert q['kills']<=q['spawned'] and all(k==FLINT for k,t in x.build.weapons)
            if learn and z:x.moves.append(z)
            steps+=int(q['ticks'])
            x.log.append(dict(tiers=[t+1 for k,t in x.build.weapons],
                   **{key:int(q[key]) for key in ('ticks','damage','kills','income','bonus')}))
            r.finish_wave(x,q)
        active=[x for x in active if x.phase!='done']
        r.menus(engine,active)
        if w in (1,4,6,9,11,14,17,20) or not active:
            live=len(active) if w<20 else sum(x.outcome!='death' for x in games)
            prefix=f"{offset+steps:10,d} / {GOAL:,} ({100*(offset+steps)/GOAL:5.1f}%)" if learn else f"{steps:10,d} test steps"
            print(f"{label} | W{w:02d} cleared {live:3d}/{len(games)} | {prefix}",flush=True)
    assert not active and steps==sum(engine.sizes[before:])
    records=[record(x) for x in games]
    assert sum(q['ticks'] for q in records)==steps
    return records,steps

def prepare(games,records):
    # Outcome-weighted imitation of the executed safety planner and guide.
    # Credit comes from full campaign success and downstream kills, not future inputs.
    def utility(q):
        return (2000*(q['outcome']!='death')+q['kills']+.30*q['income']
                +4*q['bonus']+50*q['wave'])
    moves=[];shops=[]
    for x,q in zip(games,records):
        weight=1.5-sum(utility(y)>utility(q) for y in records)/len(records)
        win=q['outcome']!='death'
        for sample in x.moves:
            obs,h,near,b,raw,adj,a,w,t,kills,_=sample
            dk=torch.zeros_like(kills)
            dk[:-2]=(kills[2:]-kills[:-2]).clamp(0,5)
            cw=weight*(1+.15*dk)
            if not win:cw*=.08 if w[0]==q['wave'] else .48
            moves.append((torch.cat((obs,h.flatten(1),near,b),1),raw,adj,a,cw))
        for obs,mask,y,w in x.trades:
            assert not mask[y] and 0<w<len(x.log)
            after=x.log[w]
            value=weight*(1 if win else .2 if w>=q['wave']-2 else .6)
            value*=1+.004*min(250,after['kills']+.25*after['income']+3*after['bonus'])
            shops.append((obs,mask,y,value))
        x.moves.clear()
        x.trades.clear()
    return [torch.cat(col) for col in zip(*moves)],tune.r.pack(shops)

def update(engine,optim,params,games,records):
    move,shop=prepare(games,records)
    nm,ns=len(move[0]),len(shop[0])
    assert ns>=math.ceil(nm/768) and nm>0
    logs=[]
    m=engine.models['loud']
    net=engine.shops['loud']
    for epoch in range(2):
        batches=torch.randperm(nm).split(768)
        metrics=[]
        for i,j in zip(batches,torch.randperm(ns).tensor_split(len(batches))):
            rows,prev,adj,act,weight=[v[i].cuda() for v in move]
            obs,mask,y,importance=[v[j].cuda() for v in shop]
            raw=cost(m,rows)
            if not epoch and not metrics:
                err=(raw.detach()-prev).abs().max().item()
                if not err<.03:raise RuntimeError(('Replay mismatch',err))
            old=rows[:,1360:1369]-adj
            # Loud's frozen melee guide has sharpness 1.1.
            logits=old+1.1*(prev-raw)
            kl=F.kl_div(logits.log_softmax(-1),old.softmax(-1),reduction='batchmean')
            lm=(F.cross_entropy(logits,act,reduction='none')*weight).sum()/weight.sum()
            pred=net(obs,mask).masked_fill(mask,-1e4)
            ls=(F.cross_entropy(pred,y,reduction='none')*importance).sum()/importance.sum()
            optim.zero_grad(set_to_none=True)
            (lm+1.5*kl+.45*ls).backward()
            torch.nn.utils.clip_grad_norm_(params,.6,error_if_nonfinite=True)
            optim.step()
            metrics.append(torch.stack((lm,ls,kl)).detach())
        logs.append(torch.stack(metrics).mean(0).tolist())
        print('  epoch',epoch+1,'/ 2 | movement loss %.4f | shop loss %.4f | KL %.6f'%tuple(logs[-1]),flush=True)
    return dict(movement_samples=nm,shop_samples=ns,updates=2*len(batches),losses=logs,replay_error=err)

def snapshot(engine,folder,history,start,seeds,parent,params):
    d=folder/'trained'
    d.mkdir(parents=True)
    hashes={}
    for net,name in zip(modules(engine),FILES):
        path=d/name
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},path)
        hashes[name]=digest(path)
        assert hashes[name]!=parent[name]
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert all(torch.equal(t.cpu(),state[k]) for k,t in net.state_dict().items())
    meta=dict(character='loud',starting_weapon='weapon_ghost_flint_1',danger=5,
              target={FLINT:6},train_seeds=seeds,hashes=hashes,parent=parent,parameters=params,
              steps=sum(q['steps'] for q in history),campaigns=len(seeds),
              shop_calls=sum(q['shop_calls'] for q in history),fallback=False,
              movement_samples=sum(q['movement_samples'] for q in history),
              shop_samples=sum(q['shop_samples'] for q in history),
              updates=sum(q['updates'] for q in history),seconds=clock()-start,history=history)
    save(d/'trained.json',meta)
    save(OUT/'progress.json',dict(phase='checkpoint',steps=meta['steps'],goal=GOAL,
            campaigns=len(seeds),checkpoint=folder.name,history=history))
    return meta

class Pair(Flint):
    # Only the model lookup key differs, never settings or the character.
    def style(self,x,w):return (6,2.7,-6,8,1.1,.62)
    def setting(self,x,w):return (.51,4.8,2.4,1,2,.49) if w>=4 else (0,)*6

def evaluate(folder,meta):
    print('Fresh paired evaluation: 64 campaigns per model; not counted toward training.',flush=True)
    assert not set(meta['train_seeds']).intersection(range(TEST,TEST+64))
    engine=Pair(128,6,{'loud':SOURCE,'trained':folder})
    try:
        games=[]
        for seed in range(TEST,TEST+64):
            for arm in ('loud','trained'):
                x=make(seed,False)
                x.kind=arm
                games.append(x)
        rows,calls=play(engine,games,False,0,'TEST')
        a,b=rows[::2],rows[1::2]
        assert all(x['seed']==y['seed'] for x,y in zip(a,b))
        def report(data):
            return dict(wins=sum(q['outcome']!='death' for q in data),mean_wave=mean(q['wave'] for q in data),
                        deaths=Counter(q['wave'] for q in data if q['outcome']=='death'),
                        steps=sum(q['ticks'] for q in data),shop_calls=sum(q['shop_calls'] for q in data))
        paired=dict(before=report(a),after=report(b),
            gained=sum(x['outcome']=='death' and y['outcome']!='death' for x,y in zip(a,b)),
            lost=sum(x['outcome']!='death' and y['outcome']=='death' for x,y in zip(a,b)))
        save(OUT/'evaluation.json',dict(scores=paired,before=a,after=b,steps=calls,
                                      hashes=meta['hashes'],parent=meta['parent'],fallback=False))
        save(OUT/'progress.json',dict(phase='done',steps=meta['steps'],campaigns=meta['campaigns'],
            checkpoint=folder.name,score=paired))
        print(f"FINAL D5 GHOST FLINT: before {paired['before']['wins']}/64, trained {paired['after']['wins']}/64.")
        print('Paired gains',paired['gained'],'losses',paired['lost'],'| Offline only. Live AI untouched.')
    finally:engine.close()

def main():
    OUT.mkdir(exist_ok=False)
    print('\nGHOST FLINT | 10,000,000-step training | D5 Loud | 20 waves | CUDA')
    print('Offline melee roster arena. Steps = active combat decisions. No shop or test padding.')
    torch.manual_seed(82810001)
    assert torch.cuda.is_available()
    tune.rank=f.score
    meta=json.loads((SOURCE/'trained/trained.json').read_bytes())
    assert meta['starting_weapon']=='weapon_ghost_flint_1'
    assert set(meta['train_seeds']).isdisjoint(range(TRAIN,TEST+64))
    parent=meta['hashes']
    assert all(digest(SOURCE/'trained'/name)==parent[name] for name in FILES)
    save(OUT/'config.json',dict(start=TRAIN,test=TEST,goal=GOAL,device=torch.cuda.get_device_name(),
        parent=parent,guide=digest(HERE/'flint_trial.py'),trainer=digest(Path(__file__)),
        backend={k:digest(D/k) for k in ('combat_v2.dll','route.dll','turn.dll','weapons.inc')},
        arena='offline-roster-builds-v1',fallback=False))
    engine=Flint(CAP,6,{'loud':SOURCE})
    initial=clock()
    progress=[];total=0;seeds=[]
    try:
        nets=modules(engine)
        counts=[sum(p.numel() for p in net.parameters()) for net in nets]
        assert sum(counts[:3])<=1536521 and counts[3]<=1000000 and sum(counts)<=2536521
        for net in nets:net.eval().requires_grad_(True)
        params=[p for net in nets for p in net.parameters()]
        opt=torch.optim.AdamW([dict(params=list(net.parameters()),lr=1.2e-5 if i==3 else 3e-6)
                              for i,net in enumerate(nets)],weight_decay=.002,fused=True)
        while total<GOAL*.985:
            remaining=GOAL-total
            n=CAP if not total else max(12,min(CAP,round(remaining*len(seeds)/total)))
            first=TRAIN+len(seeds)
            assert first+n<TEST
            ix=len(progress)+1
            games=[make(s,True) for s in range(first,first+n)]
            before=clock()
            rows,steps=play(engine,games,True,total,f'BATCH {ix:02d}')
            save(OUT/f'episodes-{ix:02d}.json',rows)
            wins=sum(q['outcome']!='death' for q in rows)
            print(f'Batch {ix} score {wins}/{n} ({100*wins/n:.1f}%) | training movement and shop...',flush=True)
            update_log=update(engine,opt,params,games,rows)
            total+=steps
            seeds.extend(range(first,first+n))
            progress.append(dict(batch=ix,first=first,steps=steps,n=n,wins=wins,
                shop_calls=sum(q['shop_calls'] for q in rows),seconds=clock()-before,**update_log))
            folder=OUT/f'batch-{ix:02d}'
            current=snapshot(engine,folder,progress,initial,seeds,parent,counts)
            assert current['steps']==total
            print(f"Checkpoint {ix:02d} verified | {total:,} steps | {len(seeds)} runs | {clock()-initial:.0f}s",flush=True)
            del games,rows
            gc.collect()
    finally:engine.close()
    print(f'Training finished: {total:,} steps, {len(seeds)} campaigns. Loading final checkpoint.')
    del engine,nets,opt,params
    torch.cuda.empty_cache()
    evaluate(folder,current)

if __name__=='__main__':main()
