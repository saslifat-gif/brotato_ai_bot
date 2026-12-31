"""Loud Ghost Flint only. Compare movement on identical v1.1 shops and weights."""
import sys, json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'offline-roster-builds-v1'))
from runs import Engine,Game,D,torch,menus,finish_wave,time,statistics,Counter

import tune,flint_shop

class Flint(Engine):
    def style(self,g,w):
        if g.mode=='press':return (10,1.8,-15,3,1,.62)
        if g.mode=='farm':return (14,2,-9,5,1,.62)
        if g.mode=='close':return (8,1.4,-23,3,1,.62)
        return super().style(g,w)
    def setting(self,g,w):
        if g.mode in ('original','save','search','balance') or (g.mode=='farm' and w in (14,19)):return super().setting(g,w)
        return (0,)*6
@torch.no_grad()
def play(start,n,modes):
    engine=Flint(n*len(modes),6,{'loud':D/'models/loud'})
    tune.rank=flint_shop.rank
    games=[]
    for seed in range(start,start+n):
        for mode in modes:
            g=Game('loud',seed,False);g.mode=mode;g.build.flint_policy=mode if mode in ('save','search','balance') else 'original';games.append(g)
    records=[];t=time.monotonic()
    try:
        for w in range(1,21):
            if not games:break
            rows,_=engine.combat(games,w)
            for g,row in zip(games,rows):
                assert row['kills']<=row['spawned']
                q={k:int(row[k]) for k in ('kills','income','damage','swings','spawned')}
                b=g.build;q.update(wallet=g.battle.start_cash,hp=b.hp,weapons=len(b.weapons))
                g.log.append(q)
                finish_wave(g,row)
                if g.phase=='done':
                    records.append(dict(mode=g.mode,seed=g.seed,wave=w,outcome=g.outcome,
                        **{k:sum(x[k] for x in g.log) for k in ('kills','income','damage','swings')},waves=g.log))
            games=[g for g in games if g.phase!='done']
            if w in (1,4,8,11,14,17,19,20):print(w,len(games),round(time.monotonic()-t,1),flush=True)
            menus(engine,games)
    finally:engine.close()
    summary={}
    for mode in modes:
        a=[d for d in records if d['mode']==mode]
        assert sorted(d['seed'] for d in a)==list(range(start,start+n))
        summary[mode]=dict(n=n,outcomes=dict(Counter(d['outcome'] for d in a)),
              **{k:round(statistics.mean(d[k] for d in a),2) for k in ('wave','kills','damage','income')})
        print(mode,summary[mode])
    (here/f'flint-{start}.json').write_text(json.dumps(dict(summary=summary,records=records)))
if __name__=='__main__':play(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
