"""Aggregate statistics. Denominators: all starts unless explicitly marked."""
import math,statistics as st
import numpy as np
from collections import Counter
def ci(k,n):
    z=1.95996398454;p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [max(0.,c-h),min(1.,c+h)]
def score(rows):
    n=len(rows);waves=[w for g in rows for w in g['waves']]
    r=dict(n=n,wins=sum(g['win'] for g in rows),boss=sum(g['win'] and g['waves'][-1]['status']==3 for g in rows))
    r['timer']=r['wins']-r['boss'];r['win_rate']=r['wins']/n
    r['mean_wave']=st.mean(g['wave'] for g in rows)
    d=(1.96931057 if n==256 else 1.96234146 if n==1000 else 1.96)*st.stdev(g['wave'] for g in rows)/math.sqrt(n) if n>1 else 0
    r['ci95']=dict(win_rate=ci(r['wins'],n),mean_wave=[r['mean_wave']-d,r['mean_wave']+d])
    r['calls']=sum(g['counts'][0] for g in rows);r['shops']=sum(g['shop_calls'] for g in rows)
    assert r['calls']==sum(w['ticks'] for w in waves)
    for i in (6,9,11,17):
        k=sum(g['wave']>i or (g['wave']==i and g['waves'][-1]['status']!=1) for g in rows)
        r[f'w{i}']=k;r[f'w{i}_survival']=k/n;r['ci95'][f'w{i}']=ci(k,n)
    for k in 'damage enemy_damage drain healing gross generated collected xp_earned kills'.split():
        total=sum(q[k] for q in waves)
        r['mean_'+k]=total/n;r[k+'_per_minute']=total*1440/r['calls']
    r['collection_efficiency']=r['mean_collected']/max(.00001,r['mean_generated'])
    for i in (4,6,9,11,17,20):
        v=[w for w in waves if w['wave']==i]
        r[f'entrants_{i}']=len(v)
        r[f'weapon_units_{i}_all_starts']=sum(w['power'] for w in v)/n
        if v:
            r[f'weapon_units_{i}_entrants']=st.mean(w['power'] for w in v)
            r[f'weapon_count_{i}_entrants']=st.mean(len(w['tiers']) for w in v)
    return r
def paired(a,b):
    assert [(g['seed'],g['character']) for g in a]==[(g['seed'],g['character']) for g in b]
    wins=sum(y['win'] and not x['win'] for x,y in zip(a,b));loss=sum(x['win'] and not y['win'] for x,y in zip(a,b))
    n=wins+loss
    diff=np.array([int(y['win'])-int(x['win']) for x,y in zip(a,b)])
    boot=np.random.default_rng(961).choice(diff,(5000,len(diff))).mean(1)
    return dict(gained=wins,lost=loss,delta=float(diff.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
        exact_p=min(1.,2*sum(math.comb(n,i) for i in range(min(wins,loss)+1))/2**n))
def diagnostic(actions,state,names,values=None):
    idx=np.arange(len(actions));before=state[:,0];end=state[:,1:];delta=end-before[:,None]
    out=dict(states=len(idx),arms={},stages={})
    for k,name in enumerate(('avoid','cautious','aggressive')):
        a=actions[:,12+k];q=delta[idx,a]
        out['arms'][name]=dict(zip('enemy_damage healing collected xp net_hp maxhp kills terminal ticks drain gross generated'.split(),q.mean(0).tolist()))
        out['arms'][name]['deaths']=int((q[:,7]==1).sum())
    for i,key in enumerate(names[1:],1):
        a,b=actions[:,i-1],actions[:,i]
        u,v=delta[idx,a],delta[idx,b]
        # A strict Pareto loss must lose material without compensating
        # health, XP, survival or kills. Not proof of long-term harm.
        def dominated(x,y):
            return (x[:,2]>y[:,2])&(x[:,0]<=y[:,0])&(x[:,4]>=y[:,4])&(x[:,3]>=y[:,3])&(x[:,6]>=y[:,6])&(x[:,7]!=1)
        r=dict(overrides=int(sum(a!=b)),rate=float(np.mean(a!=b)),pareto_lost=int(sum(dominated(u,v))),
               pareto_recovered=int(sum(dominated(v,u))),material_delta=float((v[:,2]-u[:,2]).sum()))
        if values is not None:
            r['estimated_profitable_rejected']=int(((u[:,2]>v[:,2])&(values[idx,a]>values[idx,b])).sum())
        out['stages'][key]=r
    return out
