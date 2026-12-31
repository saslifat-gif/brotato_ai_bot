from pathlib import Path
import os, hashlib

from pathlib import Path
import struct,collections
p=Path(__file__).resolve().parents[4]/Path('live-team/marathon/fresh/steamapps/common/Brotato/Brotato.pck')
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

limits={}
for family,base in (('smg',0),('slingshot',5)):
    keys=sorted(k for k in files if '/weapons/ranged/'+family+'/' in k and k.endswith('_stats.tres'))
    assert len(keys)==4
    entries=[]
    for i,k in enumerate(keys):
        q=props(k)
        assert int(q['knockback'])==base and q['can_have_negative_knockback']=='false' and q['can_have_positive_knockback']=='true'
        entries.append(dict(key=k,tier=i,base=base,negative=False,hash=hashlib.sha256(get(k)).hexdigest()))
    limits['weapon_'+family]=entries
f.close()

def bound(weapon,tier,mod):
    q=limits[weapon][tier]
    # Native base is added downstream by stone.inc. SMG has base zero.
    return max(-q['base'],mod)
for k,tiers in limits.items():
    for t,q in enumerate(tiers):
        for v in range(-30,31):
            assert q['base']+bound(k,t,v)==max(0,q['base']+v)
