"""Read-only comparison against first combat packets. No game launch."""
from collections import Counter
from statistics import mean
import gzip, json, math
from dex_trial import ROOT, reload_frames, gear, SLING, m

def main():
    dmg,coef,_,reach,*_=gear.GUNS[SLING]
    bloody=next(e for e in m.ITEMS['item_bloody_hand']['effects']
                 if e['key']=='percent_damage' and e['scale']=='lifesteal')
    counts=Counter()
    offsets=[]
    for k in range(1,15):
        folder=ROOT.parent/'trial-marathon'/f'match-{k:03d}'
        builds=json.loads((folder/'builds.json').read_bytes())
        seen=set()
        with gzip.open(folder/'samples.jsonl.gz') as f:
            for line in f:
                x=json.loads(line);w=x['wave']['number']
                if w in seen:continue
                seen.add(w)
                guns=x['combat']['weapons']
                if not guns or any(g['id']!='weapon_slingshot' for g in guns):continue
                # Each of these captures first published eight frames after start.
                counts['openings']+=1
                for i,g in enumerate(guns):
                    cut=g['cooldown_frames']-8-g['cooldown_remaining']
                    assert -1e-6<=cut<=5*i+1e-6,(k,w,i,cut)
                    if i:offsets.append(cut/i)
                if w==1:continue
                b=builds[str(w-1)];s=b['stats'];p=s['percent_damage']
                if len(guns)!=len(b['weapons']) or not all(key.startswith('weapon_slingshot_') for key in b['weapons']):
                    print('Unaligned shop snapshot, timing only',k,w,len(guns),b['weapons'])
                    continue
                if 'item_bloody_hand' in b['items']:
                    p+=bloody['value']*int(s['lifesteal']/bloody['divisor'])
                counts['waves']+=1
                for key,g in zip(b['weapons'],guns):
                    assert key.startswith('weapon_slingshot_')
                    t=int(key[-1])-1
                    cd=reload_frames((55,52,50,48)[t],s['attack_speed'])
                    raw=dmg[t]+int(coef[t]*s['ranged_damage'])
                    hit=max(1,math.floor(.5+raw*(1+p/100)))
                    counts['weapons']+=1
                    for field,v in [('range',max(40,reach[t]+s['range'])),('projectiles',1),
                                    ('cooldown_frames',cd),('damage',hit)]:
                        counts[field]+=g[field]==v
    print(dict(counts))
    print('Later-slot delays: n, full cooldown fraction, mean reduction per slot (frames)',
          len(offsets),sum(d==0 for d in offsets)/len(offsets),mean(offsets))
    assert counts['weapons']==1118 and counts['openings']==218
    assert all(counts[k]==counts['weapons'] for k in ('range','projectiles','cooldown_frames','damage'))
if __name__=='__main__':main()
