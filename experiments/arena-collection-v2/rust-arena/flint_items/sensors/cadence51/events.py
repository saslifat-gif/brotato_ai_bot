"""Danger 5: native group clocks, seeded event waves, separate RNG from shops."""
from random import Random
from math import floor
ELITES=('mom','colossus','monk','gargoyle')
BOSSES=('predator','invoker')

def calendar(seed):
    r=Random(f'cadence/calendar/{seed}')
    # Observed D5 windows. First two can roll a horde, third is elite.
    pool=list(ELITES);r.shuffle(pool)
    return {r.choice(pair):('horde' if j<2 and r.random()<.33 else pool.pop())
            for j,pair in enumerate(((11,12),(14,15),(17,18)))}

def schedule(meta,profiles,seed,w,extra,events=None):
    if events is None:events=calendar(seed)
    event=events.get(w)
    if event not in (*ELITES,None,'horde'):raise ValueError(event)
    tables=meta['timing']['waves']
    q=tables[str(w)]
    rng=Random(f'cadence/{seed}/group/{w}')
    out=[]
    def add(t,name,edge=False):
        # Native spawn_row maps angle/distance to player-relative offsets.
        # Edge groups use the outermost band, not exact native positions.
        out.append((t,profiles[name],rng.random(),1. if edge else rng.random()))
    if event in ELITES:add(1.,event)
    if w==20:
        for k in BOSSES:add(1.,k)
    for group in q['groups']+tables['all']+(tables['hordes'] if event=='horde' else []):
        if not group['first']<=w<=group['last']:continue
        if event=='horde' and group['no_horde'] or event in ELITES and group['no_elite']:continue
        t,repeats,step,dec,limit=group['timing']
        for _ in range(max(1,repeats+1)):
            if t+1>=q['duration']:break
            if rng.random()<group['chance']:
                for name,lo,hi,chance in group['units']:
                    if rng.random()>=chance:continue
                    n=rng.randint(lo,hi)
                    if name not in ('looter','evil_mob'):n=floor(n*max(0,1+.01*extra)+rng.random())
                    for j in range(n):
                        add(t+1+rng.random()*.42,name,group['edge'])
            t+=step
            step=max(limit,step-dec)
    out.sort(key=lambda item:item[0])
    if not 0<len(out)<=4096:raise ValueError(('spawn count',w,len(out)))
    return out,event=='horde'
