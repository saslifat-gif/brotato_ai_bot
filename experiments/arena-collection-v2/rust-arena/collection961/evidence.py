"""Read-only aggregate verification. Optional output in a new evidence directory."""
from pathlib import Path
import json,hashlib,sys,csv
from metrics import *
D=Path(__file__).resolve().parent
ROOT=D.parent
fit=ROOT/'runs/collection-fit-96210001'
model=ROOT/'runs/collection-heads-96320001'
v=ROOT/'runs/collection-eval-96410001'
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def main():
    p=read(v/'protocol.json');m=read(fit/'manifest.json');diag=read(model/'diagnosis.json')
    assert set(m['seeds']).isdisjoint(p['validation']+p['test'])
    assert len(set(p['validation']+p['test']))==1256
    for k,h in p['inputs']['inputs']['engine'].items():assert sha(ROOT/k)==h,k
    for k,h in p['inputs']['inputs']['files'].items():assert sha(ROOT.parent/k)==h,k
    for k,h in p['inputs']['models'].items():assert sha(model/k/'heads.pt')==h
    assert sha(model/'complete.json')==p['inputs']['head_training']
    assert sha(D/'validate_heads.py')==p['inputs']['evaluator']
    def check(key,split,n):
        path=v/split/key
        d=read(path/'result.json');rows=[]
        for file,h in d['hashes'].items():
            assert sha(path/file)==h
            rows+=read(path/file)
        assert len(rows)==n and [g['seed'] for g in rows]==p['validation' if split=='validation' else 'test']
        assert all(g['character']==p['roster'][(g['seed']-1)%9] and g['arm']==key for g in rows)
        assert all(len(g['waves'])==g['wave'] and g['win']==(g['wave']==20 and g['waves'][-1]['status'] in (2,3)) for g in rows)
        assert all(g['counts'][0]==sum(w['ticks'] for w in g['waves']) for g in rows)
        assert d['updates']==0 and not d['mpc'] and not d['fallback']
        s=score(rows);assert all(d['metrics'][k]==val for k,val in s.items())
        assert d['forecast']==d['refiner']==d['movement']==s['calls'] and d['shop']==s['shops']
        assert d['sha']==p['inputs']['models'].get(key,p['inputs']['base'])
        z=d['metrics']
        print(split,key,'n wins W6 W9 W11 W17 reach collection enemy_damage/min healing/min materials/min xp/min W9_units/all batch_ms')
        print(*[round(z[k],5) for k in ('n','wins','w6','w9','w11','w17','mean_wave','collection_efficiency','enemy_damage_per_minute',
            'healing_per_minute','collected_per_minute','xp_earned_per_minute','weapon_units_9_all_starts','inference_batch_ms_p50')])
        return rows
    if not (v/'selected.json').exists():
        print('Pending lock')
        return
    lock=read(v/'selected.json');assert sha(v/'protocol.json')==lock['protocol'] and sha(v/'validation.json')==lock['validation']
    scores={}
    for k in p['variants']:
        scores[k]=score(check(k,'validation',256))
    def rank(k):
        s=scores[k]
        return s['wins'],s['mean_wave'],-s['damage_per_minute'],-p['variants'].index(k)
    assert lock['selected']==max(p['variants'],key=rank) and lock['challenger']==max(p['variants'][1:],key=rank)
    print('LOCKED',lock['selected'],lock['challenger'])
    if not (v/'final.json').exists():return
    z=read(v/'final.json');assert sha(v/'selected.json')==z['selection_sha']
    a,b=[check(key,'final',1000) for key in ('baseline',lock['challenger'])]
    diff=paired(a,b);assert diff==z['paired']['all_starts']
    print('PAIRED',diff)
    print('character / starts / baseline / challenger / paired p')
    for k in p['roster']:
        x,y=([g for g in rows if g['character']==k] for rows in (a,b))
        print(k,len(x),sum(g['win'] for g in x),sum(g['win'] for g in y),paired(x,y)['exact_p'])
    print('verified')
if __name__=='__main__':main()
