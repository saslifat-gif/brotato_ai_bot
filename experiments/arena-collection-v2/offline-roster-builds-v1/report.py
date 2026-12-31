"""Audit the models and export only the final matched evaluation runs."""
from pathlib import Path
import csv,json,zipfile,statistics,hashlib
from collections import Counter
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(tag):return read(D/(tag+'.json'))['records']
def archive(name,files):
    out=D/name
    paths={p.relative_to(D).as_posix():p for p in files}
    manifest={k:sha(v) for k,v in paths.items()}
    with zipfile.ZipFile(out,'w',8) as z:
        for k,p in sorted(paths.items()):z.write(p,k)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in manifest.items())
    print(name,out.stat().st_size,sha(out))
def export():
    after=records('verified1')|records('verified2')
    assert len(after)==10
    summary=[];table=[];weights=[];hashes=set();parents={};modelinfo=[]
    total=0
    for k in sorted(after):
        p=D/'models'/k/'trained';meta=read(p/'trained.json')
        orig=read(D/'parents'/k/'trained/trained.json')
        assert orig['hashes']==meta['warm_start']
        parents[k]=orig
        assert meta['character']==k and meta['campaigns']==12 and min(meta['changes'].values())>0
        assert len(meta['hashes'])==4
        for f,h in meta['hashes'].items():
            assert sha(p/f)==h and h!=meta['warm_start'][f] and h not in hashes
            hashes.add(h);weights.append(p/f)
        modelinfo.append(p/'trained.json')
        test=after[k]
        src='retry' if k=='loud' else 'sling' if k in ('lucky','streamer') else 'before'
        train=set(meta['train_seeds']);ids={z['seed'] for z in test}
        baseline=[z for z in records(src)[k] if z['seed'] in ids]
        assert len(ids)==len(baseline)==len(test)==12 and not ids&train
        assert {z['seed'] for z in baseline}==ids
        assert set(x['seed'] for x in records('collect' if src=='before' else src)[k] if x['seed'] in train)==train
        total+=meta['steps']
        def wins(a):return sum(x['outcome'] in ('timer_clear','boss_clear') for x in a)
        def mean(a,f):return round(statistics.mean(x[f] for x in a),1)
        row=dict(character=k,runs=12,parent_wins=wins(baseline),trained_wins=wins(test),timer=sum(x['outcome']=='timer_clear' for x in test),
            boss=sum(x['outcome']=='boss_clear' for x in test),parent_kills=mean(baseline,'kills'),trained_kills=mean(test,'kills'),
            avg_wave=mean(test,'wave'),full_builds=sum(x['inventory']==meta['target'] for x in test),
            steps=meta['steps'],movement_examples=meta['movement'],shop_examples=meta['shop'])
        summary.append(row)
        print(k,row['parent_wins'],row['trained_wins'],row['trained_kills'],row['avg_wave'],row['full_builds'])
        for phase,arr in [('parent',baseline),('trained',test)]:
            for v in sorted(arr,key=lambda x:x['seed']):
                assert v['name']==k and all(0<=w['kills']<=w['spawned'] for w in v['waves'])
                assert all(key in meta['target'] and val<=meta['target'][key] for key,val in v['inventory'].items())
                table.append(dict(character=k,policy=phase,seed=v['seed'],outcome=v['outcome'],wave=v['wave'],kills=v['kills'],
                    special_kills=v['passive'],explosions_or_luck_triggers=v['procs'] if k in ('bull','lucky') else 0,
                    flint_attack_speed=v['bonus'],stationary_income=v['banked'],materials_collected=v['income'],
                    damage=v['damage'],max_hp=v['stats']['max_hp'],inventory=json.dumps(v['inventory'],sort_keys=True)))
    print('total',total,len(hashes),len(table))
    for f,data in [('summary.csv',summary),('paired.csv',table)]:
        with (D/f).open('w',newline='') as h:
            w=csv.DictWriter(h,list(data[0]));w.writeheader();w.writerows(data)
    (D/'parents.json').write_text(json.dumps(parents,indent=2))
    results=[D/'BUILDS.md',D/'summary.csv',D/'paired.csv',D/'parents.json',*modelinfo]
    code=[*D.glob('*.py'),*D.glob('*.cpp'),D/'weapons.inc',D/'source.json',*(D/'common_arena').glob('*.py')]
    assert all(sha(D/'common_arena'/k)==v for k,v in read(D/'source.json').items())
    archive('Roster-source-results.zip',code+results)
    archive('Roster-Windows.zip',code+results+weights+[D/f for f in ('combat_v2.dll','turn.dll','route.dll')])
if __name__=='__main__':export()
