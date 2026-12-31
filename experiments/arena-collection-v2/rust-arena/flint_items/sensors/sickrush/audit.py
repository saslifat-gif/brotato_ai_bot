"""Accounting and paired outcomes; no optimizer, no new games."""
from pathlib import Path
from statistics import mean
import json,hashlib,sys
from math import comb
root=Path(__file__).resolve().parents[3]
out=root/'runs'/('sick-rush-paired-93010001' if len(sys.argv)==1 else sys.argv[1])
load=lambda name: json.loads((out/(name+'.json')).read_bytes())
manifest=load('manifest')
results=load('summary')
assert manifest['controller']==hashlib.sha256(Path(__file__).with_name('compare.py').read_bytes()).hexdigest()
data={a:load(a) for a in manifest['arms']}
control=data['baseline']
assert not manifest['mpc'] and not manifest['fallback'] and manifest['optimizer_updates']==0
for arm,rows in data.items():
    assert [x['seed'] for x in rows]==manifest['seeds']
    q=results[arm]
    assert sum(len(x['events']) for x in rows)==q['shop_calls']
    assert sum(x['ticks'] for x in rows)==q['policy_calls']
    for x in rows:
        for z in x['waves']:
            assert z['generated']>=z['collected']>=0 and z['income']>=z['collected']
            if z['status']!=1:assert z['bank']>=z['generated']-z['collected']
    print(arm,{k:round(q[k],3) for k in ('policy_calls','shop_calls','wins','mean_wave','w9','w11','w17','mean_income_through_10','mean_damage_through_10_ex_drain','paired_p')})
    for w in (9,10,11,17):
        z=q.get('wave'+str(w))
        if z:print('wave',w,{k:round(z[k],2) for k in ('n','rate','generated','collected','income','bank','kills','redirect','contact_and_hazards')})
    def income(x):return sum(z['income'] for z in x['waves'][:10])
    print('Higher/lower pre-W11 cash earned',sum(income(y)>income(x) for x,y in zip(control,rows)),sum(income(y)<income(x) for x,y in zip(control,rows)))
print('Calls',sum(q['policy_calls'] for q in results.values()),sum(q['shop_calls'] for q in results.values()))
