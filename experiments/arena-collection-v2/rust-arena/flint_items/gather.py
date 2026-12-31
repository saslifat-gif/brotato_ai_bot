"""Pick up nearby materials through moderate pressure. No new training or physics."""
import ctypes as ct
from statistics import mean
from pathlib import Path
import math,json,time
import blue10 as b
from blue10 import sw,t,f,m,D,digest,save,torch
import numpy as np
OUT=D.parent/'runs/flint-gather-86350001'
START=86350001
DLL=D/'gather.dll'
lib=ct.CDLL(str(DLL))
P=ct.c_void_p
lib.collect_moves.argtypes=[P,ct.c_int]+[P]*7
lib.collect_moves.restype=ct.c_int
names=['calls','had_target','crowded_target','redirect','crowded_redirect']

class Collector(sw.Engine):
    """Use only with the byte-identical items arena source used to build gather.dll."""
    def planner(self,games,w):
        cfg=np.array([self.setting(x,w) for x in games],dtype='d')
        enabled=np.array([getattr(x,'collector',True) for x in games],np.int32)
        self.count=np.zeros((len(games),5),np.uint64)
        def decide(lane,a,k,adj,draw,rec,force):
            err=lib.collect_moves(lane.ptr,k,adj,draw,rec,force,cfg.ctypes.data+a*48,
                    enabled.ctypes.data+4*a,self.count.ctypes.data+40*a)
            if err:raise RuntimeError(('collect',err))
        return decide
    def combat(self,games,w,training=False,limit=0):
        rows,z=super().combat(games,w,training=training,limit=limit)
        for g,row,stats in zip(games,rows,self.count):
            if getattr(g,'collector',True):assert int(stats[0])==int(row['ticks'])
            else:assert not stats.any()
            if not hasattr(g,'routes'):g.routes=[]
            g.routes.append(dict(zip(names,map(int,stats)),materials=int(row['materials'])))
        return rows,z

def record(x):
    q=b.record(x)
    assert len(x.routes)==q['wave']
    for wave,counts in zip(q['waves'],x.routes):wave.update(counts)
    q['collector']=x.collector
    return q

def setup():
    m.install()
    b.joblib.tests()
    f.r.finish_wave=b.complete
    f.tune.rank=b.rank
    t.record=record

def campaign(seed,collector=True):
    g=b.game(seed,False,None)
    g.build.revised=True
    g.collector=collector
    return g

def report(rows):
    q=sw.stats(rows)
    waves=[w for x in rows for w in x['waves']]
    return dict(**q,**{k:sum(w[k] for w in waves) for k in names},
        material_pickups=mean(r['pickups']['materials'] for r in rows),
        income_per_minute=1440*sum(r['income'] for r in rows)/q['moves'],
        damage_per_minute=1440*sum(r['damage'] for r in rows)/q['moves'],
        per_wave=[dict(wave=j,n=len(a),**{k:mean(w[k] for w in a) for k in ('income','damage','kills','materials')})
            for j in range(1,21) if (a:=[r['waves'][j-1] for r in rows if r['wave']>=j])])

@torch.no_grad()
def main():
    p=sw.read(b.OUT/'progress.json')
    assert p['phase']=='done' and p['steps']>=b.GOAL
    source=b.OUT/p['checkpoint']
    meta=sw.read(source/'trained/trained.json')
    assert all(digest(source/'trained'/k)==v for k,v in meta['hashes'].items())
    assert set(range(START,START+64)).isdisjoint(meta['train_seeds'])
    assert digest(D/'items.dll')==sw.read(b.OUT/'manifest.json')['imports']['items.dll']
    OUT.mkdir(exist_ok=False)
    setup()
    print('MATERIALS | new pickup route vs blue rush | 64 frozen paired campaigns')
    print('No optimizer, no forced drops, no change to combat, wave or shop settings.')
    engine=Collector(128,6,{'loud':source})
    try:
        games=[campaign(s,flag) for s in range(START,START+64) for flag in (False,True)]
        rows,calls=t.play(engine,games,False,0,'GATHER D5')
        a,c=rows[::2],rows[1::2]
        assert [q['seed'] for q in a]==[q['seed'] for q in c]==list(range(START,START+64))
        assert all(x['revised'] for x in rows)
        save(OUT/'episodes.json',rows)
        old,new=report(a),report(c)
        assert new['calls']==new['moves'] and new['redirect'] and old['calls']==0
        gained=sum(x['outcome']=='death' and y['outcome']!='death' for x,y in zip(a,c))
        lost=sum(x['outcome']!='death' and y['outcome']=='death' for x,y in zip(a,c))
        common=[(x,y) for left,right in zip(a,c) for x,y in zip(left['waves'],right['waves'])
                if x['ticks']==y['ticks'] and x['ticks']>0]
        matched={k:[mean(pair[i][k] for pair in common) for i in (0,1)] for k in ('materials','income','damage')}
        result=dict(before=old,after=new,matched_same_length=matched,same_length_waves=len(common),
            gained=gained,lost=lost,hashes=meta['hashes'],checkpoint=p['checkpoint'],
            simulation=digest(D/'items.dll'),planner=digest(DLL),fallback=False)
        save(OUT/'results.json',result)
        for label,r in [('prior',old),('collector',new)]:
            print(f"{label}: {r['wins']}/64 | mean income {r['mean_income']:.1f} | per minute {r['income_per_minute']:.1f} | damage {r['mean_damage']:.1f}")
        print('Same-length paired waves:',matched,'| redirects in crowds:',new['crowded_redirect'])
    finally:engine.close()

if __name__=='__main__':main()
