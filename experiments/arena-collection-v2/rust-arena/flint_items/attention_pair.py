"""Frozen matched test with Blue10 shopping, pickup routing and both predictors."""
from attention import OUT,SEED,BLUE,load_policy,ActionForecast,runner,g,torch,digest,D,sw,save
from pathlib import Path
import math
from unittest.mock import patch

@torch.no_grad()
def main():
    assert not (OUT/'campaigns.json').exists()
    g.setup()
    print('Loud + Ghost Flint D5 | identical pickup routing and Blue10 shopping | no training')
    torch.manual_seed(SEED)
    paths={'loud':BLUE.parent,'trained':OUT}
    seeds=list(range(SEED,SEED+64))
    pins=sw.read(OUT/'manifest.json')
    assert set(seeds).isdisjoint(sw.read(BLUE/'trained.json')['train_seeds']+pins['seeds'])
    def factory(updated):
        assert updated and runner.D in paths.values()
        return load_policy(runner.D==OUT)
    prior=runner.D
    try:
        with patch.object(runner,'policies',factory):
            engine=g.Collector(128,6,paths)
    finally:runner.D=prior
    try:
        assert isinstance(engine.models['trained'].jepa,ActionForecast)
        assert not isinstance(engine.models['loud'].jepa,ActionForecast)
        games=[]
        for s in seeds:
            for kind in paths:
                x=g.campaign(s)
                x.kind=kind
                games.append(x)
        rows,calls=g.t.play(engine,games,False,0,'ATTENTION')
        save(OUT/'campaigns.json',rows)
        a,b=rows[::2],rows[1::2]
        assert [r['seed'] for r in a]==[r['seed'] for r in b]==seeds
        assert all(x['collector'] and x['revised'] for x in rows)
        old,new=g.report(a),g.report(b)
        assert old['calls']==old['moves'] and new['calls']==new['moves'] and calls==old['moves']+new['moves']
        gained=sum(x['outcome']=='death' and y['outcome']!='death' for x,y in zip(a,b))
        lost=sum(x['outcome']!='death' and y['outcome']=='death' for x,y in zip(a,b))
        n=gained+lost
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(gained,lost)+1))/2**n)
        save(OUT/'paired.json',dict(jepa=old,transformer=new,gained=gained,lost=lost,paired_p=p,
            seeds=seeds,hashes=[pins['baseline'],pins['candidate']],max_delta=float(engine.max_delta),
            arena=digest(D/'items.dll'),route=digest(g.DLL),script=digest(Path(__file__)),fallback=False))
        for label,r in [('JEPA',old),('Transformer',new)]:
            print(f"{label}: {r['wins']}/64 | wave {r['mean_wave']:.2f} | income {r['mean_income']:.1f} | damage {r['mean_damage']:.1f}")
        print('Paired wins gained',gained,'lost',lost,'p',p)
    finally:engine.close()

if __name__=='__main__':main()
