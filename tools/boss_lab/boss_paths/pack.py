from pathlib import Path
import json,gzip,base64,csv
def load(p):
    return json.loads(Path(p).read_text())
def encode(frames):
    data=json.dumps(frames,separators=(',',':')).encode()
    return base64.b64encode(gzip.compress(data,compresslevel=3,mtime=0)).decode()
summary=load('summary.json')
cases=[[],[]]
for path in map(Path,['original','combined','old-original','old-combined']):
    waves=load(path/'replay.json')
    old=str(path).startswith('old-')
    if old:waves=waves[-1:]
    for w in waves:
        fs=json.loads('['+(path/f"{w['wave']}.json").read_text()+']')
        assert len(fs)==w['ticks']+1
        assert fs[-1]['hp']==w['hp_end'] and fs[-1]['k']==w['kills'] and fs[-1]['m']==w['earned']
        assert sum(f['hit'] for f in fs)==w['damage']
        assert fs[0]['hp']==w['hp_start'] and fs[-1]['a']==-1
        assert fs[-1]['income']==w['income'] and len(fs[-1]['turrets'])==w['turrets']
        assert sum(f['income']>last['income'] for last,f in zip(fs,fs[1:]))==w['payments']
        if w['wave']==20:print(path,'hits',[(j,f['hit'],f['src']) for j,f in enumerate(fs) if f['hit']])
        for f in fs:
            for k in ('roll','risk','p','speed','immune'):del f[k]
            f['x']=round(f['x'],1);f['y']=round(f['y'],1)
            f['e']=[e if e[3] else [round(e[0]),round(e[1]),e[2],0] for e in f['e']]
            f['s']=[[round(x,1) for x in s] for s in f['s']]
            f['b']=[b[:2] for b in f['b']]
        w['data']=encode(fs)
    cases[int(old)].append(waves)
    print(path,len(waves),sum(w['ticks'] for w in waves),'ticks verified')
s=Path('viewer.html').read_text().replace('/*LICENSE*/',Path('../../../LICENSE').read_text()).replace('/*DATA*/',json.dumps(cases,separators=(',',':'))).replace('/*SUMMARY*/',json.dumps(summary))
Path('BossPaths.html').write_text(s)
