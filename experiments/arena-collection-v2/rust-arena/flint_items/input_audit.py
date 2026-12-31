"""Passive Match 046 and saved data audit. No bridge, combat or updates."""
import sys,gzip,json,tempfile
from collections import Counter
from types import SimpleNamespace as NS
import attention10 as ft
from attention10 import tx,torch,D,sw,save
import numpy as np
sys.path.insert(0,str(D.parents[1]/'trial-marathon/flint046'))
import adapter as a
P=a.D.parent/'match-046'
V=D.parent/'runs/flint-mpc-validation-87310001'
OUT=D.parent/'runs/flint-input-audit-046'
def stats(v):
    v=np.asarray(v)
    return dict(min=float(v.min()),max=float(v.max()),avg=float(v.mean()),p99=float(np.percentile(v,99)),zero_fraction=float((v==0).mean()))
def features(x,n):
    v=x.reshape(-1,9,6,4)
    return {k:stats(arr) for k,arr in dict(warning=v[...,0],bullet=v[...,1],body=v[...,2],wall=v[...,3],
        enemy=n[:,:32],shots=n[:,32:56],walls=n[:,56:60],vel=n[:,60:62],speed=n[:,62],hp=n[:,63]).items()}

@torch.inference_mode()
def main():
    assert a.pins()==a.read(P/'settings.json')['weights']
    obs=list(map(json.loads,gzip.open(P/'samples.jsonl.gz')))
    move=a.Movement()
    xy=[]
    original=move.jepa.predict
    def capture(x,h,n):
        xy.append((x.clone(),h.clone(),n.clone()))
        return original(x,h,n)
    move.jepa.predict=capture
    w=last=0
    for s in obs:
        move.predict(s,last if w==s['wave']['number'] else 0)
        move.past.extend(move.past[-1] for _ in range(11))
        w=s['wave']['number'];last=s['applied']
    x,h,n=[torch.cat(z) for z in zip(*xy)]
    hp=np.array([r['player']['health']/r['player']['max_health'] for r in obs])
    speed=np.array([r['combat']['move_speed']/600 for r in obs])
    assert np.allclose(hp,n[:,63].numpy(),atol=1e-5)
    assert np.allclose(speed,n[:,62].numpy(),atol=1e-5)
    counts=Counter(o['category'] for s in obs for o in s['pickups'])
    hidden=[max(0,s['counters']['roster_count']-len(s['enemies'])) for s in obs]
    inj=list(map(json.loads,gzip.open(P/'hits.jsonl.gz')))
    raw=dict(n=len(obs),max_hidden=max(hidden),truncated=sum(x>0 for x in hidden),
        pickup_observations=counts,frames_with_charge=sum(any(e.get('is_charging') for e in s['enemies']) for s in obs),
        before_hits=[dict(wave=z['frames'][-1]['wave']['number'],visible=len(z['frames'][-1]['enemies']),
         roster=z['frames'][-1]['counters']['roster_count'],charging=sum(e.get('is_charging',False) for e in z['frames'][-1]['enemies'])) for z in inj])
    original_features=features(x,n)
    pred=ft.reload(ft.OUT/'batch-06')
    q=pred.query(x,h,n)
    no_hp=n.clone();no_hp[:,63]=1-n[:,63]
    hp_invariant=torch.equal(q,pred.query(x,h,no_hp))
    near_effect=[i for i in range(64) if not torch.equal(q[:8],pred.query(x[:8],h[:8],n[:8]+torch.eye(64)[i]*.05))]
    def attention(q):
        weights=torch.addmm(pred.bias,q.reshape(-1,32),pred.keys).softmax(-1)
        return dict(max_weight=stats(weights.amax(-1)),effective_examples=stats(1/weights.square().sum(-1)))
    compare=dict(match046=attention(q),frozen_support=attention(pred.keys.T.contiguous()[:1024]))
    arc=np.load(tx.data.OUT/'targets.npz')
    xarc=arc['x'][arc['seed']<tx.data.HOLD]
    arch=features(xarc[:,:216],xarc[:,1296:1360])
    wr=a.wr
    shop=a.Shop(move);tokens=[]
    shop.net.register_forward_pre_hook(lambda net,args:tokens.append(args[0][~args[1]].clone()))
    events=list(map(json.loads,(P/'shop.jsonl').read_bytes().splitlines()))
    seen=list(map(json.loads,(P/'flint-shop.jsonl').read_bytes().splitlines()))
    with tempfile.TemporaryDirectory() as name:
        rolls=0
        for i,(e,v) in enumerate(zip(events,seen)):
            if not i or (e['wave']['number'],e['phase'])!=(events[i-1]['wave']['number'],events[i-1]['phase']):rolls=0
            e['ui']={'actions':e.pop('actions')}
            menu=NS(stats=Counter(v['stats']),hp=v['stats']['max_hp'],_shop_rerolls=rolls,upgrade_rolls=rolls,output=ft.Path(name),rejected=set())
            move.safe=v['comfortable']
            shop.choose(menu,e,None)
            if v['selected']==4:rolls+=1
        replay=list(map(json.loads,(ft.Path(name)/'flint-shop.jsonl').read_bytes().splitlines()))
    equal=[u['legal']==v['legal'] and np.allclose(u['logits'],v['logits'],atol=.0001) for u,v in zip(seen,replay)]
    t=torch.cat(tokens)
    assert torch.isfinite(t).all() and torch.isfinite(x).all() and torch.isfinite(n).all()
    wi=next(i for i,r in enumerate(seen) if r['choice']=='item_weird_ghost')
    token=tokens[wi][seen[wi]['legal'].index(seen[wi]['selected'])]
    shop_metrics=dict(calls=len(tokens),exact=sum(equal),rows=len(t),clip_counts={i:int(c) for i,c in enumerate((t.abs()>4).sum(0)) if c},
        ghost_start_hp_feature=float(token[84+wr.SIDE.index('hp_start_next_wave')]),ghost_max_hp_feature=float(token[30+wr.KEYS.index('max_hp')]),
        ghost_logits_match=bool(equal[wi]),max_abs=float(t.abs().max()))
    # Direct comparison with the old simulator data that populated the support memory.
    print('raw',raw,'non-influential near indices',sorted(set(range(64))-set(near_effect)),'HP invariant',hp_invariant)
    print('live vs training [mean, max, nonzero %]')
    for k in original_features:
        print(k,[[round(z[k]['avg'],4),round(z[k]['max'],4),round((1-z[k]['zero_fraction'])*100,3)] for z in [original_features,arch]])
    print(compare,shop_metrics)
    OUT.mkdir(exist_ok=False)
    save(OUT/'audit.json',dict(match=raw,features=original_features,archived_training=arch,
        unchanged_when_flipping_hp=hp_invariant,near_sensitive=near_effect,shop=shop_metrics,attention=compare,
        note='Archived simulator data is the older forecast support source. Match replay repeats sparse observations, not exact online history.'))
if __name__=='__main__':main()
