"""Paired development trial, same parent, no optimization."""
from joint10 import *
from events import calendar
from math import comb
O=ROOT/'runs/sick11-compare-92510001'
def main():
    O.mkdir(exist_ok=False)
    init()
    seeds=list(range(92510001,92510033))
    arms=['original','shop','dodge','both']
    r.save(O/'manifest.json',dict(pins=pins(),parent=MAN['hashes'],seeds=seeds,arms=arms,mpc=False,updates=0))
    engine=Engine(128)
    try:
        games=engine.play(seeds*4,'PAIRED',arms=[arm for arm in arms for s in seeds])
        data={a:[record(g) for g in games if g.arm==a] for a in arms}
        for a,rows in data.items():
            assert [q['seed'] for q in rows]==seeds
            r.save(O/(a+'.json'),rows)
    finally:engine.close()
    for a,b in [('original','dodge'),('shop','both')]:
        for x,y in zip(data[a],data[b]):assert x['waves'][:10]==y['waves'][:10]
    reports={}
    for arm,rows in data.items():
        q=metrics(rows);reports[arm]=q
        for w in (11,17):
            wave=[x['waves'][w-1] for x in rows if x['wave']>=w]
            q['w%d_enter'%w]=len(wave)
            if wave:q['w%d_damage_per_min'%w]=1440*sum(t['damage']-t['drain_hp'] for t in wave)/sum(t['ticks'] for t in wave)
        q['event11']={key:[sum(x['wave']>11 for x in rows if calendar(x['seed']).get(11,'normal')==key),
                           sum(calendar(s).get(11,'normal')==key for s in seeds)] for key in ('normal','horde','colossus','mom','gargoyle','monk')}
        print(arm,q)
    r.save(O/'summary.json',reports)
if __name__=='__main__':main()
