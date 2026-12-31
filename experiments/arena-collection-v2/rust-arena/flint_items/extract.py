"""Read only plain, numeric game resource definitions and isolated unlock flags."""
from pathlib import Path
import os, hashlib
D=Path(__file__).resolve().parent
os.chdir(D.parent)
from pathlib import Path
import struct,collections
p=Path('../live-team/marathon/fresh/steamapps/common/Brotato/Brotato.pck')
f=p.open('rb')
f.seek(84)
u=lambda:struct.unpack('<I',f.read(4))[0]
files={}
for i in range(u()):
 k=f.read(u()).rstrip(b'\0').decode()
 files[k]=struct.unpack('<QQ',f.read(16))
 f.read(16)
def get(k):
 pos,n=files[k]
 f.seek(pos)
 return f.read(n)
import re
def props(k):
 s=get(k).decode().split('[resource]')[-1]
 return dict(re.findall(r'^([a-z0-9_]+) = "?([^"\n]*)',s,re.M))
def refs(k):
 return {int(i):key for key,i in re.findall(r'ext_resource path="([^"]+)" type="Resource" id=(\d+)',get(k).decode())}
def fx(k):
 r=refs(k)
 return [props(r[int(i)]) for i in re.findall(r'ExtResource\( (\d+) \)',props(k).get('effects',''))]
items={props(k).get('my_id'):k for k in files if k.startswith("res://items/all/00_base_game/") and k.endswith('_data.tres')}
up=[k for k in files if 'upgrade' in k and k.endswith('_data.tres')]
import json
s=json.loads(next(Path('../live-team/marathon/fresh/profile/Brotato').glob('*/save_v3_0.json')).read_bytes())
def ident(t):
 n=5381
 for c in t:n=(33*n+ord(c))&0xffffffff
 return n

def card(k,kind):
 q=props(k)
 name=q['my_id']
 unlocked=(ident(q['upgrade_id']) in s['upgrades_unlocked'] if kind=='upgrade' else ident(name) in s['items_unlocked'])
 effects=[]
 for e in fx(k):
  effects.append(dict(key=e['key'].removeprefix('stat_'),value=int(e['value']),
     custom=e.get('custom_key',''),scale=e.get('stat_scaled','').removeprefix('stat_'),
     divisor=int(e.get('nb_stat_scaled',1)),second=float(e.get('value2',0)),chance=float(e.get('chance',0))))
 return dict(id=name,kind=kind,tier=int(q['tier']),base=int(q['value']),cap=int(q.get('max_nb',-1)),
       loot=q.get('can_be_looted')=='true',unlocked=unlocked,effects=effects)
cards={name:card(k,'item') for name,k in items.items() if name}
upgrades=[card(k,'upgrade') for k in up if ident(props(k).get('upgrade_id','')) in s['upgrades_unlocked']]
assert len(upgrades)==64 and len(cards)==192
drops={}
for k in files:
 if '/enemies/crash_zone/' in k and k.endswith('.tres') and b'base_drop_chance' in get(k):
  q=props(k)
  drops[Path(k).stem.removesuffix('_stats')]=[float(q['base_drop_chance']) if q['can_drop_consumables']=='true' else 0,float(q['item_drop_chance'])]
food={props(k)['my_id']:int(fx(k)[0]['value']) for k in files if k.startswith('res://items/consumables/') and k.endswith('_data.tres') and ident(props(k)['my_id']) in s['consumables_unlocked']}
assert len(food)==3 and 'baby_alien' in drops
with (D/'catalog.json').open('x') as out:json.dump(dict(items=cards,upgrades=upgrades,drops=drops,food=food,source=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()),out,indent=1)
print(len(cards),'base game',sum(c['unlocked'] for c in cards.values()),'unlocked',len(upgrades),'upgrade cards',len(drops),'drop profiles',food)
