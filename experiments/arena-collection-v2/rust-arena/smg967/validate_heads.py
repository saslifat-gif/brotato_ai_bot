"""Fixed matched campaign validation, followed by a write-once final comparison."""
from pathlib import Path
from learn import *
import gc
RUN=ROOT/'runs/smg-eval-97010001'
V=list(range(97010001,97010257))
TEST=list(range(97110001,97111001))
CANDIDATES=('baseline','q_only','joint')
RULE='wins, mean wave, lower total damage per minute, earlier checkpoint; test baseline and top challenger only'
def check():
    info=r.read(TRAIN/'complete.json');d=r.read(TRAIN/'diagnosis.json')
    assert info['diagnosis']==sha(TRAIN/'diagnosis.json') and d['sources']==provenance()
    assert d['fit_hash']==sha(OUT/'complete.json')
    assert all(sha(D/k)==v for k,v in d['files'].items())
    assert all(r.read(TRAIN/q['arm']/'checkpoint.json')==q and sha(TRAIN/q['arm']/'heads.pt')==q['hash']
            and sha(TRAIN/q['arm']/'optimizer.pt')==q['optimizer'] and q['parent']==BASE for q in info['models'])
    return dict(base=BASE,inputs=provenance(),head_training=sha(TRAIN/'complete.json'),
        models={q['arm']:q['hash'] for q in info['models']},evaluator=sha(Path(__file__)))
def frozen(key):
    net=load()
    if key!='baseline':
        net.extra=Heads().cuda()
        net.extra.load_state_dict(r.weights(TRAIN/key/'heads.pt'),strict=True)
        net.eval().requires_grad_(False)
        assert sum(p.numel() for p in net.parameters())<=2536521
    assert all(not p.requires_grad for p in net.parameters())
    return net
def run(key,seeds,split,pins):
    assert check()==pins
    path=RUN/split/key;path.mkdir(parents=True)
    rows=[];meta={}
    net=frozen(key);e=Experiment(net,128)
    start=time.monotonic()
    try:
        for j in range(0,len(seeds),128):
            if (RUN/'STOP').exists():raise SystemExit('Stopped between blocks')
            print(split,key,'campaigns',j+1,'to',min(len(seeds),j+128),flush=True)
            block=e.play([(s,ARMS.index(key)) for s in seeds[j:j+128]])
            assert all(g['character']=='sick' and all(w['knockback']==max(0,w['raw_kb']) for w in g['waves']) for g in block)
            assert [q['seed'] for q in block]==seeds[j:j+128]
            assert all(g['wave']==20 or g['waves'][-1]['status']==1 for g in block)
            rows.extend(block)
            file=path/f'episodes-{j//128:02d}.json'
            r.save(file,block);meta[file.name]=sha(file)
            q=score(rows);counts=np.array([g['counts'] for g in rows]).sum(0)
            times=np.array(e.latency)
            q.update(inference_batch_ms_p50=float(np.median(times[:,0])),
                inference_batch_ms_p95=float(np.percentile(times[:,0],95)),
                inference_us_per_active_move=float(1e3*times[:,0].sum()/e.calls),
                seconds=time.monotonic()-start,override_rate=float(counts[42]/counts[0]))
            assert int(times[:,1].sum())==q['calls']==e.calls and q['shops']==e.shops and not e.taps
            r.save(path/'progress.json',q)
            print('%s %s: %d/%d wins, W6 %d W9 %d W17 %d, collection %.2f%% damage/min %.2f GPU batch %.3f ms'%(
                split,key,q['wins'],len(rows),q['w6'],q['w9'],q['w17'],100*q['collection_efficiency'],q['damage_per_minute'],q['inference_batch_ms_p50']),flush=True)
        assert [g['seed'] for g in rows]==seeds and e.delta<.003
        stats=dict(key=key,metrics=q,hashes=meta,sha=pins['models'].get(key,BASE),parent=BASE,
            movement=e.calls,forecast=e.calls,refiner=e.calls,shop=e.shops,heads=e.calls if key!='baseline' else 0,
            mpc=False,fallback=False,updates=0,parity=e.delta,audit=audit(counts),
            by_character={k:score([g for g in rows if g['character']==k]) for k in ROSTER})
        r.save(path/'result.json',stats)
    finally:e.close()
    del e,net;gc.collect();torch.cuda.empty_cache()
    assert check()==pins
    return stats,rows
def comparison(first,second):
    return dict(all_starts=paired(first,second),characters={k:paired([g for g in first if g['character']==k],
                               [g for g in second if g['character']==k]) for k in ROSTER})
def main():
    init();pins=check();RUN.mkdir(exist_ok=False)
    assert not (set(V)&set(TEST)) and not set(V+TEST)&set(r.read(OUT/'manifest.json')['seeds'])
    r.save(RUN/'protocol.json',dict(inputs=pins,validation=V,test=TEST,rule=RULE,variants=CANDIDATES,
        roster=ROSTER,assignment='Sick + starting SMG; same opening, campaign and action draws in each arm',
        training='none',survival_denominator='all starts',mpc=False,fallback=False))
    protocol=sha(RUN/'protocol.json')
    vals={};pairs={}
    for key in CANDIDATES:
        s,rows=run(key,V,'validation',pins)
        if key=='baseline':base=rows
        else:pairs[key]=comparison(base,rows)
        vals[key]=s
    def rank(key):
        q=vals[key]['metrics']
        return q['wins'],q['mean_wave'],-q['damage_per_minute'],-CANDIDATES.index(key)
    r.save(RUN/'validation.json',dict(results=vals,paired=pairs))
    lock=dict(rule=RULE,selected=max(CANDIDATES,key=rank),challenger=max(CANDIDATES[1:],key=rank),
        protocol=protocol,validation=sha(RUN/'validation.json'),hashes={k:v['sha'] for k,v in vals.items()})
    with (RUN/'selected.json').open('x') as f:json.dump(lock,f)
    digest=sha(RUN/'selected.json')
    print('Locked',lock['selected'],'| paired final baseline vs',lock['challenger'],digest,flush=True)
    def verify():
        assert sha(RUN/'selected.json')==digest and sha(RUN/'protocol.json')==protocol and sha(RUN/'validation.json')==lock['validation']
        assert check()==pins
    verify();a,first=run('baseline',TEST,'final',pins)
    verify();b,second=run(lock['challenger'],TEST,'final',pins)
    verify()
    result=dict(selection_sha=digest,selected=lock['selected'],baseline=a,challenger=b,paired=comparison(first,second))
    r.save(RUN/'final.json',result)
    print('LOCKED independent result',a['metrics']['wins'],b['metrics']['wins'],result['paired']['all_starts'],flush=True)
if __name__=='__main__':main()
