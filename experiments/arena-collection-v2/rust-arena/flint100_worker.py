"""One isolated Ghost Flint training trial or the single locked paired test."""
import json, time, math, sys, gc
from statistics import mean
from collections import Counter
from pathlib import Path
import flint_train as t
from flint_trial import torch, tune, D, digest, score
from flint_train import SOURCE, FILES, make, save, modules, update, snapshot

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/flint-wb100-84110001'
TRAIN,VAL,TEST=84110001,84210001,84310001
GOAL=100_000_000
def read(p):return json.loads(p.read_bytes())

W9=read(ROOT/'runs/flint-wb-83110001/locked.json')['config']
parent=read(SOURCE/'trained/trained.json')
assert parent['starting_weapon']=='weapon_ghost_flint_1'
assert set(parent['train_seeds']).isdisjoint(range(TRAIN,TEST+256))
assert all(digest(SOURCE/'trained'/k)==parent['hashes'][k] for k in FILES)

class Engine(t.Pair):
    def setting(self,x,w):
        if w==9:
            return W9['radius'],W9['orbit'],W9['risk'],W9['inertia'],2.,W9['lookahead']
        c=x.build.trial_config
        if c and 5<=w<=11:
            return c['radius'],c['orbit'],c['risk'],1.,2.,c['lookahead']
        return super().setting(x,w)

def rank(menu,ids,logits,profile):
    # Reweight legal card stats, *not* offers, prices, masks or game stats.
    cfg=menu.build.trial_config
    if cfg and 4<=menu.wave<=10:
        logits=logits.copy()
        for j,i in enumerate(ids):
            if i>=4:continue
            card=menu.cards[i]
            if card['weapon']:continue
            delta=card['delta']
            bias=cfg['defense']*(75*delta.get('armor',0)+19*delta.get('max_hp',0)
                                      +19*delta.get('dodge',0)+33*delta.get('lifesteal',0))
            bias+=cfg['tempo']*(18*delta.get('speed',0)+14*delta.get('attack_speed',0)
                                    +55*delta.get('melee_damage',0))
            logits[j]+=bias/3.
    return score(menu,ids,logits,profile)

def game(seed,learn,cfg,kind='loud'):
    x=make(seed,learn)
    x.build.trial_config=cfg
    x.kind=kind
    return x

def stats(rows):
    outcomes=Counter(q['outcome'] for q in rows)
    wins=outcomes['timer_clear']+outcomes['boss_clear']
    assert wins+outcomes['death']==len(rows) and all(q['wave']==20 or q['outcome']=='death' for q in rows)
    return dict(wins=wins,n=len(rows),win_rate=wins/len(rows),timer=outcomes['timer_clear'],
                boss=outcomes['boss_clear'],w9=sum(x['wave']>9 for x in rows),
                moves=sum(x['ticks'] for x in rows),shop_calls=sum(x['shop_calls'] for x in rows),
                **{'mean_'+k:mean(x[k] for x in rows) for k in ('wave','damage','kills','income')})

def check_stop():
    if (OUT/'STOP').exists():raise SystemExit('Stop requested; preserving verified checkpoints')

def train(d,job):
    c=job['config']
    ix=job['trial']
    t.OUT=d
    t.GOAL=GOAL
    start=time.monotonic()
    engine=Engine(128,6,{'loud':SOURCE})
    try:
        nets=modules(engine)
        counts=[sum(p.numel() for p in net.parameters()) for net in nets]
        assert sum(counts[:3])<=1536521 and counts[3]<=1000000 and sum(counts)<=2536521
        for net in nets:net.eval().requires_grad_(True)
        params=[p for net in nets for p in net.parameters()]
        opt=torch.optim.AdamW([dict(params=list(net.parameters()),lr=c['shop_lr'] if i==3 else c['move_lr'])
                              for i,net in enumerate(nets)],weight_decay=.002,fused=True)
        progress=[];seeds=[];total=0
        while True:
            check_stop()
            remaining=job['target']-total
            # Never truncate a campaign. Adjust the next trial's target to carry over
            # small differences. The final trial crosses 100M on a full batch.
            if total and (remaining<=0 or (not job['last'] and remaining<300000)):break
            n=128 if not total else min(128,max(12,round(remaining*len(seeds)/total)))
            first=TRAIN+len(seeds)
            assert first+n<VAL
            j=len(progress)+1
            games=[game(s,True,c) for s in range(first,first+n)]
            before=time.monotonic()
            rows,steps=t.play(engine,games,True,job['offset']+total,f'T{ix:02d} B{j:02d}')
            save(d/f'rollout-{j:02d}.json',rows)
            report=stats(rows)
            print(f"Train | wins {report['wins']}/{n} | damage {report['mean_damage']:.1f} | mean wave {report['mean_wave']:.2f}",flush=True)
            metrics=update(engine,opt,params,games,rows)
            total+=steps
            seeds.extend(range(first,first+n))
            progress.append(dict(batch=j,first=first,steps=steps,seconds=time.monotonic()-before,**report,**metrics))
            folder=d/f'batch-{j:02d}'
            meta=snapshot(engine,folder,progress,start,seeds,parent['hashes'],counts)
            assert meta['steps']==total
            done=job['offset']+total
            save(OUT/'progress.json',dict(phase='training',trial=ix,steps=done,goal=GOAL,
                    trial_steps=total,checkpoint=str(folder.relative_to(OUT)),batch=progress[-1]))
            print(f"Verified {done:,}/{GOAL:,} training steps | T{ix:02d} checkpoint {j:02d} | {meta['updates']} updates this trial",flush=True)
            del games,rows
            gc.collect()
        save(d/'trained-index.json',dict(checkpoint=folder.name,hashes=meta['hashes'],
             train_steps=total,updates=meta['updates'],campaigns=meta['campaigns'],
             movement_samples=meta['movement_samples'],shop_samples=meta['shop_samples'],
             shop_calls=meta['shop_calls'],seconds=meta['seconds'],fallback=False))
        return folder
    finally:engine.close()

def validate(d,job,folder):
    check_stop()
    gc.collect()
    torch.cuda.empty_cache()
    engine=Engine(128,6,{'loud':folder})
    try:
        games=[game(seed,False,job['config']) for seed in range(VAL,VAL+128)]
        rows,_=t.play(engine,games,False,0,f"VAL {job['trial']:02d}")
        summary=stats(rows)
        save(d/'validation.json',dict(summary=summary,rows=rows,hashes=read(folder/'trained/trained.json')['hashes'],
            fallback=False,wall_ms_per_active_decision=1000*float(sum(engine.timing))/summary['moves']))
        print(f"Validation: {summary['wins']}/128 wins | W9 {summary['w9']}/128 | damage {summary['mean_damage']:.1f}",flush=True)
    finally:engine.close()

def test():
    lock=read(OUT/'locked.json')
    d=OUT/lock['folder']
    ck=d/lock['checkpoint']
    assert read(ck/'trained/trained.json')['hashes']==lock['hashes']
    assert lock['config']==read(d/'job.json')['config']
    engine=Engine(128,6,{'loud':SOURCE,'swept':ck})
    original=[];swept=[]
    try:
        for i in range(4):
            check_stop()
            games=[]
            for seed in range(TEST+64*i,TEST+64*(i+1)):
                games+=[game(seed,False,None),game(seed,False,lock['config'],'swept')]
            rows,_=t.play(engine,games,False,0,f'HELD OUT {i+1}/4')
            original.extend(rows[::2]);swept.extend(rows[1::2])
            save(OUT/f'holdout-{i+1}.json',rows)
        assert [r['seed'] for r in original]==[r['seed'] for r in swept]==list(range(TEST,TEST+256))
        pairs=list(zip(original,swept))
        gained=sum(a['outcome']=='death' and b['outcome']!='death' for a,b in pairs)
        lost=sum(a['outcome']!='death' and b['outcome']=='death' for a,b in pairs)
        n=gained+lost
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(gained,lost)+1))/2**n)
        a,b=stats(original),stats(swept)
        save(OUT/'evaluation.json',dict(previous_w9=a,challenger=b,gained=gained,lost=lost,paired_p=p,
             previous_hashes=parent['hashes'],challenger_hashes=lock['hashes'],fallback=False,
             wall_ms_per_active_decision=1000*float(sum(engine.timing))/(a['moves']+b['moves'])))
        print(f"HELD OUT | previous W9 {a['wins']}/256 | trained {b['wins']}/256 | +{gained} -{lost} | p={p:.4f}")
    finally:engine.close()

def main():
    torch.manual_seed(TRAIN)
    tune.rank=rank
    assert torch.cuda.is_available()
    if sys.argv[1]=='test':
        test()
        return
    d=OUT/sys.argv[1]
    job=read(d/'job.json')
    ck=train(d,job)
    validate(d,job,ck)

if __name__=='__main__':main()
