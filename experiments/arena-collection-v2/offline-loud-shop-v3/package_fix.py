"""Build a minimal, tested overlay and paired results without any game or checkpoint files."""
from pathlib import Path
import hashlib,json,subprocess,sys,zipfile
from loud_patch import FILES,ROOT,HERE,state,selftest
def read(name):return json.loads((HERE/name).read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
assert state(ROOT)=='original'
selftest()
for name in FILES[:2]:
    assert (HERE/Path(name).name).read_bytes()==(HERE/'candidate'/name).read_bytes()
checks=read('checks.json')
assert checks['checks']['menus']==206 and len(checks['unsuccessful_buys'])==14
assert checks['corrected']['fee']==30
paired=read('paired-46273001.json')
b,a=[paired['results'][k] for k in ('before','after')]
assert b['outcomes']['death']==a['outcomes']['death']==2
assert b['cases_above_500']==16 and a['cases_above_500']==0
held=read('flint-76716001.json')
def outcomes(mode):
    rows=[d for d in held['records'] if d['mode']==mode]
    assert len(rows)==64
    return {d['seed'] for d in rows if d['outcome']!='death'}
old,new=outcomes('original'),outcomes('search')
print('Ghost Flint',held['summary'],'gained',len(new-old),'lost',len(old-new))
section=f"""

### Independent Ghost Flint result

In 64 paired runs the original cleared {len(old)} and the early search option cleared {len(new)}. The new option gained {len(new-old)} clears and lost {len(old-new)} on individual seeds. These are offline results only.
"""
doc=HERE/'README.md'
doc.write_text(doc.read_text(encoding='utf8').split('### Independent Ghost Flint result')[0].rstrip()+section,encoding='utf8')
paths=['README.md','check_shop.py','test_rolls.py','compare_shop.py','loud_patch.py','live_rank.py','loud_move.py','ghost.py','flint_shop.py','package_fix.py','checks.json','paired-46273001.json','flint-76714001.json','flint-76715001.json','flint-76716001.json']
paths+=['candidate/'+f for f in FILES]+['original/'+Path(f).name for f in FILES]
dest=HERE/'Loud-fix.zip'
manifest={p:sha((HERE/p).read_bytes()) for p in paths}
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for p in paths:z.write(HERE/p,HERE.name+'/'+p)
    z.writestr(HERE.name+'/manifest.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
print('package',dest.stat().st_size,sha(dest.read_bytes()))
