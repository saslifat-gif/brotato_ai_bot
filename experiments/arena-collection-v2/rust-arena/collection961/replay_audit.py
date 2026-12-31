"""Descriptive native trace screen, never a source of training examples."""
import gzip,json,math
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parents[2]/'trial-marathon'
tot=defaultdict(Counter);sources=Counter()
for folder in sorted(root.glob('match-0[0-5][0-9]')):
 if int(folder.name[-3:])>50 or not (folder/'verified.json').exists():continue
 v=json.loads((folder/'verified.json').read_bytes())
 if v.get("danger")!=5 or v.get('retries') or v.get('partial') or not (folder/'samples.jsonl.gz').exists():continue
 t=tot[v['character']]
 t["matches"]+=1
 builds=json.loads((folder/'builds.json').read_bytes())
 for line in gzip.open(folder/'samples.jsonl.gz'):
  x=json.loads(line);a=x['requested'];b=x['applied'];s=x['source'];pl=x['player'];pos=pl['position'];w=x['wave']['number']
  if not isinstance(a,int) or not isinstance(b,int) or not (0<=a<9 and 0<=b<9):continue
  t['frames']+=1;t['switch']+=a!=b
  radius=150*(1+builds.get(str(w-1),{}).get('stats',{}).get('pickup_range',0)/100)
  speed=x['combat'].get('move_speed') or 450
  dirs=[(0,0),(0,-1),(0,1),(-1,0),(1,0),(-.707,-.707),(.707,-.707),(-.707,.707),(.707,.707)]
  can=[0]*9
  for o in x['pickups']:
   if o.get('category')!='material':continue
   p=o['position'];dx=p['x']-pos['x'];dy=p['y']-pos['y'];r=math.hypot(dx,dy)
   if r<radius+20 or r>radius+speed*.4:continue
   vel=o.get('velocity') or {}
   if math.hypot(vel.get('x',0),vel.get('y',0))>750:continue
   for j,(u,z) in enumerate(dirs):
    q=min(.4*speed,max(0,u*dx+z*dy))
    can[j]+=math.hypot(dx-u*q,dy-z*q)<=radius
  if max(can):
   t['opp']+=1;t['requested']+=bool(can[a]);t['applied']+=bool(can[b]);t['blocked']+=can[a]>0 and not can[b];t['rescued']+=can[b]>0 and not can[a]
   if can[a]>0 and not can[b]:sources[s]+=1
   if pl['health']>=.9*pl['max_health']:t['healthy']+=1;t['pass']+=not can[b]
for k,v in tot.items():print(k,dict(v))
print('all',dict(sum(tot.values(),Counter())),'blocked',sources)