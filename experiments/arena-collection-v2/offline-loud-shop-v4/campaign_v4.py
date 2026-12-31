"""Frozen-v3 baseline and joint Loud v4 rollouts. No live-game connection."""
from collections import Counter
from pathlib import Path
import sys, time, statistics
from route import Route
from tune import Loud, r, torch, np, finish_wave
from v4.loud_move import style, pins
from ref import live_rank
from common_arena.economy import ACTIONS

D=r.CODE
PARENT=r.root/'loud-live-11'
PINS=r.read(D/'ref/loud-pins.json')
assert pins()==PINS
assert r.digest(D/'ref/live_rank.py')==PINS['live_rank.py']
ORIGINAL=r.root/'offline-wr-campaign11-fast/runs/matched64'
TRAIN=81530101
TEST=81540101


def load_motion(model,folder,special=False):
    for name,net in [('temporal',model.model),('jepa',model.jepa),('refiner',model.refiner)]:
        path=folder/(name+'.pt')
        if folder.parent==PARENT:
            assert r.digest(path)==PINS[('w17-' if special else '')+path.name]
        net.load_state_dict(r.weights(path),strict=True)


class Engine(Route):
    def style(self,g,w):return style(w)


def baseline(m):
    ids,features=r.offers(m)
    return ids,features


def decisions(engine,games,mode):
    v3=mode=='baseline'
    if not v3:import policy_v4 as pv
    pending=[g for g in games if g.phase not in ('done','combat')]
    while pending:
        started=time.perf_counter()
        n=len(pending); width=100 if v3 else pv.WIDTH
        size=6 if v3 else ACTIONS
        x=torch.zeros(n,size,width);pad=torch.ones(n,size,dtype=torch.bool)
        priors=torch.zeros(n,size);options=[]
        for i,g in enumerate(pending):
            m=g.menu
            if len(m.events)>150:raise RuntimeError(('shop loop',g.seed,m.wave,m.events[-8:]))
            if v3:ids,features=baseline(m)
            else:
                ids,features,values=pv.encode(m)
                assert set(ids)=={j for j,v in enumerate(m.mask()) if v}
                priors[i,:len(ids)]=torch.tensor(values)
            options.append(ids)
            x[i,:len(ids)]=torch.tensor(features,dtype=torch.float32);pad[i,:len(ids)]=False
        logits=engine.shop(x.cuda(),pad.cuda()).cpu()
        if not v3:logits=pv.blend(logits,priors,pad)
        assert torch.isfinite(logits).all()
        latency=(time.perf_counter()-started)*1e3/n
        for i,g in enumerate(pending):
            m=g.menu;ids=options[i];score=logits[i,:len(ids)].tolist()
            if v3:
                if m.phase=='upgrade' and m.mask()[4] and m.paid<4:
                    ids.append(4);score.append(0.)
                action=live_rank.rank(m,ids,score,'burst')
            elif mode=='train':
                dist=logits[i].softmax(0)
                a=int(torch.multinomial(dist,1,generator=g.gen));action=ids[a]
                if len(ids)>1:
                    g.trades.append((x[i].clone(),pad[i].clone(),priors[i].clone(),a,logits[i].clone(),m.wave))
            else:action=ids[int(logits[i].argmax())]
            g.latency.append(latency)
            if m.phase=='shop':
                for j,c in enumerate(m.cards):
                    if c and c['id'] in ('item_handcuffs','item_torture','item_blood_donation') and m.mask()[j]:
                        g.offers[c['id']]+=1
            assert g.step(action)==0 and g.build.cash>=0
        pending=[g for g in pending if g.phase not in ('done','combat')]


@torch.no_grad()
def run(mode,n,start,tag):
    v3=mode=='baseline';train=mode=='train';tic=time.monotonic()
    assert 1<=n<=128 and (start+n<=TEST if train else start>=TEST)
    seeds=set(range(start,start+n))
    for folder in (ORIGINAL/'trained',PARENT/'w17-71241001'):
        assert not seeds.intersection(r.read(folder/'trained.json')['train_seeds'])
    r.D=ORIGINAL
    for f in ('wr-shop.pt','temporal.pt','jepa.pt','refiner.pt'):
        assert r.digest(r.D/'trained'/f)==PINS[f]
    engine=Engine(n, min(4,n), True)
    dest=D/tag;dest.mkdir(exist_ok=False)
    try:
        if not v3:
            import policy_v4 as pv
            engine.shop=pv.make_net(engine.shop).cuda().eval().requires_grad_(False)
        if mode=='joint':
            meta=r.read(D/'trained/trained.json')
            assert not seeds.intersection(meta['train_seeds'])
            for f,h in meta['hashes'].items():assert r.digest(D/'trained'/f)==h
            engine.shop.load_state_dict(r.weights(D/'trained/shop-v4.pt'))
            load_motion(engine.model,D/'trained')
        games=[Loud(seed) for seed in sorted(seeds)]
        for g in games:
            g.cfg='burst:radius';g.moves=[];g.trades=[];g.steps=0;g.latency=[];g.offers=Counter()
            g.gen=torch.Generator().manual_seed(g.seed*17+1)
        records=[]
        for wave in range(1,21):
            if not games:break
            if wave==17:load_motion(engine.model,PARENT/'w17-71241001',True)
            if wave==18:load_motion(engine.model,D/'trained' if mode=='joint' else PARENT/'weights')
            rows,samples=engine.combat(games,wave,training=train and wave!=17)
            for g,row,sample in zip(games,rows,samples):
                g.steps+=int(row['ticks'])
                if train and len(sample):g.moves.append(sample)
                finish_wave(g,row)
                if g.phase!='done':continue
                rec=dict(seed=g.seed,outcome=g.outcome,wave=wave,steps=g.steps,
                    damage=sum(w['damage_taken'] for w in g.waves),income=sum(w['materials_picked_up'] for w in g.waves),
                    wave17_hp=g.waves[16]['opening']['max_hp'] if wave>=17 else None,
                    wallet=g.build.cash,items=g.build.items,offers=g.offers,actions=Counter(e['role'] for e in g.events),
                    shop_ms=statistics.median(g.latency) if g.latency else None)
                records.append(rec)
                r.save(dest/f'{g.seed}.json',dict(record=rec,waves=g.waves,events=g.events))
                if train:
                    torch.save(dict(move=[torch.cat(q) for q in zip(*g.moves)],shop=r.pack(g.trades),record=rec),dest/f'{g.seed}.pt')
            games=[g for g in games if g.phase!='done']
            decisions(engine,games,mode)
            if wave in (1,5,8,11,14,17,19,20):print(tag,wave,'active',len(games),'seconds',round(time.monotonic()-tic,1),flush=True)
        assert sorted(q['seed'] for q in records)==sorted(seeds)
        summary=dict(mode=mode,n=n,steps=sum(q['steps'] for q in records),outcomes=Counter(q['outcome'] for q in records),
          deaths=Counter(q['wave'] for q in records if q['outcome']=='death'),seconds=time.monotonic()-tic,
          actions=sum((q['actions'] for q in records),Counter()),max_delta=engine.max_delta)
        print(summary,flush=True);r.save(dest/'results.json',dict(summary=summary,records=records))
    finally:engine.close()

if __name__=='__main__':
    mode,tag,n=sys.argv[1:4];run(mode,int(n),TRAIN if mode=='train' else TEST,tag)
