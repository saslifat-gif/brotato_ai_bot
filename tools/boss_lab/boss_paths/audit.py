from collections import defaultdict,Counter
from pathlib import Path
from statistics import mean
import math,json,csv
def records(tag,block):
    with open(f'{tag}-{block}.csv') as f:
        return [{k:int(v) if k not in ('policy','scale','guns','actions','event','xp') else v for k,v in r.items()} for r in csv.DictReader(f)]
def read(tag,blocks=(6000,8000)):
    runs=defaultdict(list)
    for block in blocks:
        for row in records(tag,block):runs[row['seed']].append(row)
    assert set(runs)=={s for b in blocks for s in range(b,b+128)}
    return dict(runs)
def check(tag):
    runs=read(tag)
    for g in runs.values():
        assert [r['wave'] for r in g]==list(range(1,len(g)+1))
        assert (g[0]['hp_start'],g[0]['cash'],g[0]['guns'])==(10,30,'1')
        assert len(g)==20 or g[-1]['clear']==0
        for r in g:
            assert bool(r['clear'])==(r['hp_end']>0)
            assert r['payments']*24<=r['stopped']<=r['ticks']
            assert r['payments']<=r['income']<=25*r['payments'] and r['income']<=r['earned']
            assert 0<=r['turrets']<=4 and r['armor']>=2*r['turrets']
        for a,b in zip(g,g[1:]):
            assert a['clear'] and a['cash']+a['earned']+a['harvest']-a['spent']==b['cash']>=0
            assert a['turrets']+a['actions'].split().count('turret')==b['turrets']
            assert a['armor']+2*a['actions'].split().count('turret')<=b['armor']
            if tag in ('combined','build','save_pause') and a['guns'].count('-')==5 and 5<=a['wave']<=16:
                assert b['cash']>=min(100 if a['wave']<=7 else 50,a['cash']+a['earned']+a['harvest'])
    wins={s for s,g in runs.items() if g[-1]['clear']}
    clear=[sum(len(g)>=w and g[w-1]['clear'] for g in runs.values()) for w in range(1,21)]
    def avg(key,w=20):return round(mean(sum(r[key] for r in g[:w]) for g in runs.values()),2)
    def at(key,w):return round(mean(g[w-1][key] for g in runs.values() if len(g)>=w),2)
    out=dict(variant=tag,wins=len(wins),reached20=clear[18],bosses_defeated=sum(g[-1]['both_killed'] for g in runs.values()),
             mean_cleared=round(sum(clear)/len(runs),3),income=avg('income'),payments=avg('payments'),income8=avg('income',8),earned8=avg('earned',8),
             spent8=avg('spent',8),level9=at('level',9),turrets9=at('turrets',9),armor9=at('armor',9),armor20=at('armor',20),turrets20=at('turrets',20),
             block1=sum(s<8000 for s in wins),block2=sum(s>=8000 for s in wins),clear=clear)
    return runs,wins,out
if __name__=='__main__':
    data={}
    for variant in ('original','pause','build','combined','save_pause','turrets'):
        if not Path(variant+'-8000.csv').exists():continue
        runs,wins,out=check(variant)
        if variant=='original':base=runs;old=wins
        assert all(a['event']==b['event'] for s,g in runs.items() for a,b in zip(g,base[s]))
        n=len(wins^old)
        out['only_new']=len(wins-old);out['only_old']=len(old-wins)
        out['paired_p']=min(1,2*sum(math.comb(n,i) for i in range(min(len(wins-old),len(old-wins))+1))/(2**n))
        print(out)
        data[variant]=out
    Path('summary.json').write_text(json.dumps(data,indent=2))
    if data:
        with open('summary.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=[k for k in data['original'] if k!='clear'],extrasaction='ignore',lineterminator='\n')
            w.writeheader();w.writerows(data.values())
