"""Paired D5 evaluations with the original movement, menus and seed streams."""
import sys,time,json,importlib.util,statistics
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent
root=here.parent
base=root/'offline-loud-smg-campaign11'
sys.path.insert(0,str(base))
from route import Route
import tune
from tune import Loud,r,torch,menus,finish_wave
def read_rank(p):
    spec=importlib.util.spec_from_file_location('decision',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.rank
ranks={'before':read_rank(root/'loud-live-11/live_rank.py'),'after':read_rank(here/'live_rank.py')}
timings={k:[] for k in ranks}
def compare(m,ids,logits,k):
    t=time.perf_counter_ns()
    choice=ranks[k](m,ids,logits,'burst')
    timings[k].append((time.perf_counter_ns()-t)/1000)
    return choice
@torch.no_grad()
def test(start,n):
    assert not set(range(start,start+n))&set(r.read(r.D/'trained/trained.json')['train_seeds'])
    for p in (base/'trials').glob('*/results.json'):
        d=r.read(p)
        assert not set(range(start,start+n))&set(range(d['start'],d['start']+d['count']))
    for k in ('wr-shop.pt','temporal.pt','jepa.pt','refiner.pt'):
        assert r.digest(r.D/'trained'/k)==r.digest(root/'loud-live-11/weights'/k)
    tune.rank=compare
    engine=Route(n*2,5,True)
    records=[];tic=time.monotonic()
    try:
        games=[]
        for seed in range(start,start+n):
            for k in ranks:
                g=Loud(seed);g.build_style=k;g.cfg='burst:radius'
                g.money=[];g.durations=[];games.append(g)
        for w in range(1,21):
            if not games:break
            for g in games:g.money.append(g.build.cash)
            rows,_=engine.combat(games,w)
            for g,row in zip(games,rows):
                finish_wave(g,row)
                if g.phase=='done':
                    records.append(dict(policy=g.build_style,seed=g.seed,outcome=g.outcome,wave=w,
                       taken=sum(q['damage_taken'] for q in g.waves),money=g.money,
                       collected=sum(q['materials_picked_up'] for q in g.waves),
                       hp=g.build.hp,armor=g.build.effective()['armor'],bosses=int(row['bosskills'])))
            games=[g for g in games if g.phase!='done']
            menus(engine,games)
            if w in (1,8,12,14,17,19):print(w,len(games),round(time.monotonic()-tic,1))
    finally:engine.close()
    summary={}
    for k in ranks:
        a=[d for d in records if d['policy']==k]
        assert sorted(q['seed'] for q in a)==list(range(start,start+n))
        cash=[v for q in a for v in q['money'][13:]]
        summary[k]=dict(n=n,outcomes=dict(Counter(d['outcome'] for d in a)),
           waves=statistics.mean(d['wave'] for d in a),damage=statistics.mean(d['taken'] for d in a),
           late_wallet=statistics.mean(cash),wallet_max=max(cash),cases_above_500=sum(x>=500 for x in cash),
           rank_us=statistics.median(timings[k]),hp=statistics.mean(d['hp'] for d in a),armor=statistics.mean(d['armor'] for d in a))
        print(k,summary[k])
    r.save(here/('paired-'+str(start)+'.json'),dict(results=summary,records=records))
if __name__=='__main__':test(int(sys.argv[1]),int(sys.argv[2]))
