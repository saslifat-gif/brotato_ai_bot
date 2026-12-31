from route import Route
from gear import *
from tune import torch,menus,finish_wave,time,sys
import statistics
from native import Lanes
REDO=['loud','lucky','streamer']
def offset(k):return 750 if k in ('lucky','streamer') else 500 if k=='loud' else 0
TRAIN=74911001
EVAL=74951001
class Engine(Route):
    def style(self,g,w):
        name=g.kind
        if name=='loud':return (6,2.7,-6,8,1.1,.62)
        if name in ('lucky','streamer'):
            return (14 if w<9 else 6,2.1,4 if w<=7 else 23,2 if w<8 else 5,1.1,.64)
        if name in ('multitasker',):return (7.5,1.8,-10,6 if w in (11,14,16,19,20) else 4,1.1,.63)
        if name=='bull':return (5,1.3,-16,1.25,1.04,.55)
        if w in (9,11,14,16,18,19):return (1,4,25,5,1.25,.62)
        if w<=7:return (12 if name=='lucky' else 10,1.6,0,.6,1,1)
        if w==20:return (0,2,2,3,1,1)
        return (8 if name=='lucky' else 5.5,2.4,5.2,2.1,1,1)
    def setting(self,g,w):
        if g.kind in ('bull',):return (0,0,0,0,0,0)
        if g.kind=='soldier':return (0,0,0,0,0,0)
        if g.kind in ('lucky','streamer'):return (.66,5.5,2.5,1.5,2.1,.61) if w in (9,11,14,16,19) else (0,0,0,0,0,0)
        if g.kind=='loud':return (.51,4.8,2.4,1,2,.49) if w>=4 else (0,0,0,0,0,0)
        if w not in (14,19):return (0,0,0,0,0,0)
        if g.kind in ('loud','multitasker'):return (.5,3.5,1.7,1,3,.44)
        return super().setting(g,w)
def check():
    lane=Lanes(1)
    try:
        for k in NAMES:
            g=Game(k,51);b=g.build
            assert b.danger==5 and b.cash==30
            if k=='bull':
                assert b.hp==30 and b.burst==30 and not b.weapons
                b.stats['drain']=1;g.battle=Fight(b,1,51)
            if k=='mutant':
                assert b.stats['items_price']==50 and b.xpm>2.9
            if k=='multitasker':
                b.weapons*=12;assert b.hp==25 and b.guns()[0]['raw']==52 and b.effective()['percent_damage']==-40
                g.battle=Fight(b,1,51)
            if k=='streamer':
                b.cash=200;g.battle=Fight(b,1,51)
            lane.start(0,g.battle)
            for i in range(24):lane.forced([0])
            row=lane.result(0)
            if k=='bull':assert row['procs']==1
            if k=='streamer':assert row['banked']==6
            if k=='sick':assert row['hp']==21
            assert row['kills']<=row['spawned']
            print(k,b.weapons[:1],b.hp,'OK')
    finally:lane.close()
@torch.no_grad()
def play(names,n,start,tag,collect=False):
    assert len(names)*n<=128
    paths={k:D/('models' if tag=='after' else 'parents')/k for k in names}
    if not collect:
        for name in names:
            step=offset(name)
            assert set(range(start+step,start+n+step)).isdisjoint(range(TRAIN+step,TRAIN+step+12))
    engine=Engine(n*len(names),6,paths)
    seeds=list(range(start,start+n))
    if tag=='retry':
        seeds=list(range(TRAIN+500,TRAIN+512))+list(range(EVAL+500,EVAL+512))
    if tag=='sling':seeds=list(range(TRAIN+750,TRAIN+762))+list(range(EVAL+750,EVAL+762))
    games=[Game(k,seed+(offset(k) if tag=='after' else 0),collect) for k in names for seed in seeds]
    t=time.monotonic();records={k:[] for k in names}
    try:
        for w in range(1,21):
            if not games:break
            rows,samples=engine.combat(games,w,training=collect)
            for g,row,sample in zip(games,rows,samples):
                assert row['passive']<=row['kills']<=row['spawned'],row
                q={k:int(row[k]) for k in ('kills','passive','procs','income','bonus','banked','damage','ticks','swings','spawned')}
                b=g.build;q.update(wallet=g.battle.start_cash,hp=b.hp,weapons=len(b.weapons))
                g.log.append(q)
                if collect and g.seed<TRAIN+1000 and len(sample):g.moves.append(sample)
                finish_wave(g,row)
                if g.phase=='done':
                    a=dict(name=g.kind,seed=g.seed,wave=w,outcome=g.outcome,
                       **{k:sum(x[k] for x in g.log) for k in ('kills','passive','procs','income','bonus','banked','damage','ticks','swings')},
                       inventory=dict(Counter(k for k,tier in b.weapons)),items=dict(b.items),stats=dict(b.effective()),waves=g.log)
                    records[g.kind].append(a)
                    if collect and g.seed<TRAIN+1000:
                        folder=D/'data'/g.kind;folder.mkdir(exist_ok=True,parents=True)
                        torch.save(dict(move=[torch.cat(p) for p in zip(*g.moves)],shop=r.pack(g.trades)),folder/f'{g.seed}.pt')
            games=[g for g in games if g.phase!='done']
            if w in (1,4,8,11,14,17,19,20):print(tag,w,len(games),round(time.monotonic()-t,1),flush=True)
            menus(engine,games)
    finally:engine.close()
    for name,a in records.items():
        assert sorted(q['seed'] for q in a)==[i+(offset(name) if tag=='after' else 0) for i in seeds]
        print(tag,name,dict(Counter(q['outcome'] for q in a)),round(statistics.mean(q['kills'] for q in a)))
    r.save(D/(tag+'.json'),dict(records=records,seconds=time.monotonic()-t,cuda_error=engine.max_delta))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='collect':check();play(NAMES,12,TRAIN,'collect',True)
    elif mode=='retry':play(['loud'],24,TRAIN+500,'retry',True)
    elif mode=='sling':play(['lucky','streamer'],24,TRAIN+750,'sling',True)
    else:play(NAMES,12,EVAL,mode)
