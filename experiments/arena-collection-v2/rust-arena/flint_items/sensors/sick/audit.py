"""Read-only review of the paired full campaigns; produces a separate summary."""
from build import sha,ROOT,D,DLL
from math import comb
import json
from statistics import mean
from collections import Counter
from sustainable import CORE,AVOID
out=ROOT/'runs/sick-smg-91610001'
read=lambda p:json.loads(p.read_bytes())
manifest=read(out/'manifest.json')
assert manifest['dll']==sha(DLL) and manifest['script']==sha(D/'trial.py') and manifest['strategy']==sha(D/'sustainable.py')
assert not manifest['mpc'] and not manifest['fallback'] and manifest['optimizer_updates']==0
models=ROOT.parent/'offline-roster-builds-v1/models/sick/trained'
assert all(sha(models/k)==h for k,h in manifest['models'].items())
summary=read(out/'summary.json')
def clear(x):return x['outcome'] in ('timer_clear','boss_clear')
def review(arm):
    data=read(out/(arm+'.json'))
    assert [x['seed'] for x in data]==manifest['ids']
    r=summary['arms'][arm]
    assert len(data)==r['n'] and sum(map(clear,data))==r['wins']
    assert sum(len(x['events']) for x in data)==r['shop']
    assert sum(w['ticks'] for x in data for w in x['waves'])==r['calls']
    for episode in data:
        events=episode['events']
        assert all(e['cash']>=0 and e['wave']<20 for e in events)
        for w in episode['waves']:
            assert 1<=len(w['tiers'])<=6 and all(1<=t<=4 for t in w['tiers'])
        if arm=='guide':
            assert not set(episode['items']).intersection(AVOID|{'item_fin','item_community_support'})
            assert not any(e['role']=='upgrade' and (e['card'].startswith('upgrade_lifesteal_') or
                e['card'].startswith('upgrade_hp_regeneration_')) for e in events)
        if clear(episode):assert len(episode['waves'])==20
    agg=dict(r);agg.pop('items')
    agg['core']={k:sum(x['items'].get('item_'+k,0)>0 for x in data) for k in CORE}
    agg['deaths']=dict(Counter(len(x['waves']) for x in data if not clear(x)))
    agg['openings']={}
    for w in (4,6,9,12,15,20):
        wave=[x['waves'][w-1] for x in data if len(x['waves'])>=w]
        if not wave:continue
        agg['openings'][w]=dict(entered=len(wave),six=sum(len(v['tiers'])==6 for v in wave),
            six_blue_or_higher=sum(len(v['tiers'])==6 and min(v['tiers'])>=2 for v in wave),
            **{k:round(mean(v['stats'][k] for v in wave),2) for k in wave[0]['stats']})
    print(arm,{k:v for k,v in agg.items() if k!='openings'},agg['openings'].get(9))
    return data,agg
stock,a=review('stock')
guide,b=review('guide')
for x,y in zip(stock,guide):
    assert x['waves'][0]==y['waves'][0]
wins=sum(clear(y) and not clear(x) for x,y in zip(stock,guide))
losses=sum(clear(x) and not clear(y) for x,y in zip(stock,guide))
n=wins+losses
p=min(1,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)
result=dict(stock=a,guide=b,guide_only=wins,stock_only=losses,paired_two_sided_p=p,
    manifest_sha256=sha(out/'manifest.json'),episodes_sha256={k:sha(out/(k+'.json')) for k in ('stock','guide')})
print('Guide-only, stock-only, paired p:',wins,losses,p)
with (out/'audit.json').open('x') as f:json.dump(result,f,indent=2)
