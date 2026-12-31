"""Read-only native shop rescore, all inventory control checks are synthetic."""
from upgrade import plan,SMG
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
import json
from copy import deepcopy

def proposal(screen):
    assert screen['phase']=='shop' and screen['build']['character_id']=='character_sick'
    guns=[g['id'] for g in screen['build']['weapons']]
    assert all(k in [SMG+'_'+str(t+1) for t in range(4)] for k in guns)
    stats=Counter({k[5:]:v for k,v in screen['build']['stats'].items() if k.startswith('stat_')})
    offers=[]
    for i,a in enumerate(screen['actions']):
        c=a.get('choice') or {}
        if not (a.get('enabled') and a.get('role')=='buy' and a.get('name')=='BuyButton' and c.get('affordable')):continue
        if c.get('id')!=SMG+'_'+str(c.get('tier',-1)+1):continue
        offers.append((i,c['tier'],c['price']))
    return plan([int(g[-1])-1 for g in guns],screen['counters']['materials'],offers,stats)

def check():
    cases=0
    for held in combinations_with_replacement(range(4),6):
        for t in range(4):
            for rd in (0,4,10,25,48):
                s=Counter(ranged_damage=rd,attack_speed=35)
                assert plan(held,49,[(0,t,50)],s) is None
                p=plan(held,50,[(0,t,50)],s)
                if p:
                    assert p.price==50 and len(p.final)==6
                    if p.merge>=0:
                        k=held[p.merge]
                        assert k<3 and held.count(k)>=2 and p.gain>=-1e-6
                    else:assert t in held and t<3
                cases+=1
    match=Path(__file__).resolve().parents[4]/'trial-marathon/match-048'
    screens=[json.loads(l) for l in (match/'shop.jsonl').read_bytes().splitlines()]
    results={i:proposal(screens[i]) for i in (34,74,83,87)}
    a,b,c,d=results.values()
    assert a.merge>=0 and a.tier==2 and a.final==(0,0,0,1,1,2) and a.price==116
    assert b.tier==1 and b.price==83 and b.merge<0
    assert c is None and d.tier==2 and 3 in d.final
    q=deepcopy(screens[34]);q['actions'][a.index]['enabled']=False
    assert proposal(q) is None
    q=deepcopy(screens[34]);q['counters']['materials']=115
    assert proposal(q) is None
    print('Passed',cases,'full-inventory cases; recorded screens:',results)
    print('Proposal only. Match 048 bridge does not expose the Sick combine popup in evaluation mode.')
if __name__=='__main__':check()
