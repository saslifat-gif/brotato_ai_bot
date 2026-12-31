from resume_strike import *
@torch.no_grad()
def main():
    VALID.mkdir(exist_ok=False)
    meta=sw.read(RUN/'manifest.json')
    assert meta['sources']==pins()
    final=sw.read(RUN/'training.json')[-1]
    assert final['steps']>=GOAL and min(final['delta'].values())>0
    seeds=list(range(VAL,VAL+16))
    assert set(seeds).isdisjoint(s for c in sw.read(RUN/'training.json') for s in c['seeds'])
    result={}
    for name in ['start','trained']:
        torch.manual_seed(VAL)
        net=make(training_stats(),RUN/final['checkpoint'])
        if name=='start':upload(net,torch.load(RUN/'initial.pt',map_location='cpu',weights_only=True))
        with session(net,False) as e:
            rows,n=g.t.play(e,games(seeds),False,0,'PAIRED '+name)
            assert [r['seed'] for r in rows]==seeds and not e.records and not e.shop_samples
            g.b.joblib.verify(rows)
            result[name]=dict(**report(rows),**motion_totals(rows))
            assert result[name]['policy_calls']==n and e.menu_calls==result[name]['shop_calls']
            save(VALID/(name+'.json'),rows)
            print(name,result[name],flush=True)
    save(VALID/'paired.json',dict(results=result,hash=final['hash'],initial=meta['initial'],seeds=seeds,fallback=False,mpc=False))
if __name__=='__main__':main()
