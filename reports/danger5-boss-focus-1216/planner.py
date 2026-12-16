"""Offline or read-only shadow planner for Well-Rounded SMG shops."""
import json,sys,math,statistics
from collections import defaultdict
from pathlib import Path
from capture import collect,key
from itertools import permutations
from functools import lru_cache

def rate(w,n,discount=0,free=0):
    if free:return 0
    return math.ceil((3*w//4+(n+1)*max(1,2*w//5))*(100-min(90,max(0,discount)))/100)

def dps(guns,stats):
    a,r,p,c=stats
    speed=1+a/100 if a>=0 else 1/(1-a/100)
    mult=speed*(1+min(100,max(0,c+1))*.005)
    return sum(max(1,([0,3,4,5,8][t]+[0,.5,.6,.7,.8][t]*r)*(1+p/100))/
               (.15 if t==4 else .17) for t in guns)*mult

def options(r):
    return tuple(tuple(o[:6]) for o in r['opts'] if o[1]>=0 and
                 (o[0].startswith('weapon_smg_') or (o[0].startswith('item_') and any(v>0 for v in o[2:6]))))

def plans(g,s,b,offers):
    yield g,s,b,()
    for i,o in enumerate(offers):
        name,cost,*effects=o
        if b<cost:continue
        guns=list(g)
        if name.startswith('weapon_smg_'):
            t=int(name[-1])
            if len(guns)<6:guns.append(t)
            elif t in guns and t<4:guns[guns.index(t)]+=1
            else:continue
        after=tuple(x+y for x,y in zip(s,effects))
        for ng,ns,nb,names in plans(tuple(sorted(guns)),after,b-cost,offers[:i]+offers[i+1:]):
            yield ng,ns,nb,(name,)+names

def groups(rows):
    result=defaultdict(list)
    for r in rows:
        if r['phase']=='shop':result[r['run'],r['w']].append(r)
    return result

def forecast(rows,anchor):
    # Train only on earlier, separate runs. Preserve pairs of net income and next opening offers.
    w=anchor['w']
    history=groups([r for r in rows if r['time']<anchor['time'] and r['run']!=anchor['run']])
    future=[]; draws=[]
    for (run,wave),shop in history.items():
        if wave!=w:continue
        nxt=history.get((run,w+1))
        if nxt and shop[-1]['role']=='next_wave':
            # Residual is a proxy: a final pending purchase can make logged cash too high.
            net=nxt[0]['cash']-shop[-1]['cash']
            if net>=0:future.append((net,options(nxt[0])))
        for i,r in enumerate(shop[:-1]):
            if r['role']=='reroll' and {o[0] for o in r['opts']}!={o[0] for o in shop[i+1]['opts']}:
                draws.append(options(shop[i+1]))
    return future,draws

def evaluate(g,s,b,offers,fee,future,draws):
    # Equal weight on this wave and the following wave. Reoptimize after seeing a draw.
    @lru_cache(None)
    def finish(g,s,b):
        now=dps(g,s)
        if not future:return now
        later=statistics.mean(max(dps(x,y) for x,y,_,_ in plans(g,s,b+income,shop)) for income,shop in future)
        return (now+later)/2
    candidates=[]
    for x,y,cash,items in plans(g,s,b,offers):
        candidates.append((finish(x,y,cash),cash,items))
        if cash>=fee and draws:
            rolled=statistics.mean(max(finish(u,v,z) for u,v,z,_ in plans(x,y,cash-fee,draw)) for draw in draws)
            candidates.append((rolled,cash-fee,items+('reroll',)))
    val,remaining,actions=max(candidates,key=lambda a:(a[0],a[1],-len(a[2])))
    return dict(plan=list(actions) or ['save'],fee=fee,estimated_score=round(val,2),
                save_score=round(finish(g,s,b),2),remaining_before_new_offers=remaining,
                income_samples=[x for x,_ in future],reroll_samples=len(draws))

def match(save,r):
    return (r['phase']=='shop' and abs(r['time']-save['time'])<5 and
            all(r[k]==save[k] for k in ('w','cash','weapons','items')) and
            sorted(o[0] for o in r['opts'])==save['offers'] and
            all(isinstance(x,(int,float)) and math.isfinite(x) for x in save['stats']) and
            bool(save['weapons']) and all(x.startswith('weapon_smg_') for x in save['weapons']))

def analyze(rows,saves):
    result=[];seen=set()
    for a in sorted(saves,key=lambda x:x['time']):
        matches=[r for r in rows if match(a,r)]
        if not matches:continue
        r=min(matches,key=lambda x:abs(x['time']-a['time']))
        if r['time'] in seen:continue
        seen.add(r['time'])
        g=tuple(int(x[-1]) for x in a['weapons']);s=tuple(a['stats']);b=a['cash']
        future,draws=forecast(rows,r)
        offers=options(dict(r,opts=[o for o in r['opts'] if o[-1]]))
        fee=rate(r['w'],a['paid'],a['reduction'],a['free'])
        pred=evaluate(g,s,b,offers,fee,future,draws)
        result.append(dict(run=r['run'],wave=r['w'],cash=b,stats=s,guns=g,logged=r['chosen'],**pred))
    return result

def hindsight(rows,start,end):
    # Upper bound with perfect knowledge of subsequent offers, restricted to observed rerolls.
    shop=groups(rows)[(start['run'],start['wave'])]
    screens=[shop[0]]+[shop[i+1] for i,r in enumerate(shop[:-1]) if r['role']=='reroll']
    g=tuple(start['guns']);s=tuple(start['stats']);w=start['wave']
    front={(g,s):(start['cash'],[])}
    best=(0,0,[])
    for i,r in enumerate(screens):
        after={}
        for (x,y),(money,route) in front.items():
            for u,v,cash,items in plans(x,y,money,options(r)):
                log=route+[list(items)]
                best=max(best,(dps(u,v),cash,log))
                remain=cash-rate(w,i)
                if remain>=0 and remain>after.get((u,v),(-1,None))[0]:after[u,v]=(remain,log)
        front=after
    actual=dps(tuple(int(x[-1]) for x in end['weapons']),end['stats'])
    return dict(wave=w,observed_rerolls=len(screens)-1,actual_final_estimate=round(actual,2),
        hindsight_estimate=round(best[0],2),estimated_difference_pct=round((best[0]/actual-1)*100,1),
        remaining=best[1],baskets_in_order=best[2])

if __name__=='__main__':
    data=[json.loads(Path(x).read_text())for x in sys.argv[1:]] or [collect()]
    rows=max((x['rows'] for x in data),key=len)
    saves=[s for x in data for s in x['saves']]
    out=analyze(rows,saves)
    print(json.dumps(out,indent=2))
