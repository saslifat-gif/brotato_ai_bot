"""Matched-seed development trial before updating any weights."""
from train import *
from math import comb
from statistics import mean
OUT=ROOT/'runs/sick-merge-compare-93110001'
def main():
    init()
    OUT.mkdir(exist_ok=False)
    ids=list(range(93110001,93110065))
    r.save(OUT/'manifest.json',dict(seeds=ids,pins=pins(),parent=rush.SHA,optimizer_updates=0,mpc=False,fallback=False,collector='rush'))
    e=Engine(128);arms=['stock','merge']
    e.policies=[arm for arm in arms for _ in ids]
    try:
        games=e.play(ids*2,'PAIRED')
        data={k:[record(g) for g in games if g.policy==k] for k in arms}
        for arm,rows in data.items():
            assert [x['seed'] for x in rows]==ids
            r.save(OUT/(arm+'.json'),rows)
    finally:e.close()
    stats={}
    for key,rows in data.items():
        q=metrics(rows)
        q['opening_tiers']={w:[round(mean(x['waves'][w-1]['tiers'].count(t) for x in rows if x['wave']>=w),2) for t in range(1,5)]
                            for w in (8,11,14,17) if any(x['wave']>=w for x in rows)}
        stats[key]=q
        print(key,q)
    assert stats['stock']['manual_merges']==0 and stats['merge']['manual_merges']>0
    assert all(a['waves'][0]==b['waves'][0] for a,b in zip(data['stock'],data['merge']))
    for label,fn in [('w11',lambda x:x['wave']>11),('wins',lambda x:x['outcome']!='death')]:
        plus=sum(fn(b) and not fn(a) for a,b in zip(data['stock'],data['merge']))
        minus=sum(fn(a) and not fn(b) for a,b in zip(data['stock'],data['merge']))
        n=plus+minus
        stats[label]=dict(plus=plus,minus=minus,p=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n))
    r.save(OUT/'summary.json',stats)
if __name__=='__main__':main()
