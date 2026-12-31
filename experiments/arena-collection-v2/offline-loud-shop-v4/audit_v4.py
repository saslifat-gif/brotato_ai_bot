"""Verify local outcomes, generate paired results and create an offline handoff."""
import csv, json, statistics, zipfile, hashlib
from collections import Counter
from pathlib import Path
from campaign_v4 import D, PINS, TRAIN, TEST, r, pins


def verify(tag,start,n):
    result=r.read(D/tag/'results.json');rows=result['records']
    assert sorted(q['seed'] for q in rows)==list(range(start,start+n))
    sales=0;roles=Counter();actions=Counter()
    for rec in rows:
        q=r.read(D/tag/f"{rec['seed']}.json")
        assert q['record']==rec and len(q['waves'])==rec['wave']
        assert all(w['outcome']=='timer_clear' for w in q['waves'][:-1])
        last=q['waves'][-1];assert last['outcome']==rec['outcome']
        if last['outcome']!='death':
            assert last['wave']==20 and last['hp']>0
            if last['outcome']=='boss_clear':assert last['bosses_killed']==2
        else:assert last['hp']<=0
        assert sum(w['damage_taken'] for w in q['waves'])==rec['damage']
        assert sum(w['materials_picked_up'] for w in q['waves'])==rec['income']
        assert Counter(e['role'] for e in q['events'])==rec['actions']
        for i,e in enumerate(q['events']):
            assert e['cash']>=0
            actions[e['role']]+=1
            if e['role']=='sell':
                assert e['cost']<=0
                follow=q['events'][i+1]
                sales+=int(follow['role']=='buy' and follow['card'].startswith('weapon_smg_') and follow['wave']==e['wave'])
        roles[rec['outcome']]+=1
    assert roles==result['summary']['outcomes'] and actions==result['summary']['actions']
    summary=dict(result['summary'],immediate_replacements=sales)
    for metric in ('wave','income','damage','wave17_hp','shop_ms'):
        summary[metric]=round(statistics.mean(q[metric] for q in rows if q[metric] is not None),3)
    return {q['seed']:q for q in rows},summary


def main():
    assert pins()==PINS
    meta=r.read(D/'trained/trained.json')
    assert meta['train_seeds']==list(range(TRAIN,TRAIN+96)) and meta['parent']==PINS
    assert all(r.digest(D/'trained'/k)==h for k,h in meta['hashes'].items())
    assert all(r.digest(D/'common_arena'/k)==h for k,h in r.read(D/'source.json').items())
    _,train=verify('rollout',TRAIN,96)
    assert meta['steps']==train['steps'] and meta['menus']==sum(train['actions'].values())
    runs={};summary={}
    for key in ('base64','frozen64','joint64'):
        runs[key],summary[key]=verify(key,TEST,64)
    pairs=Counter();rows=[]
    for seed,a in sorted(runs['base64'].items()):
        b=runs['joint64'][seed]
        pairs['v3_'+str(a['outcome']!='death')+'_v4_'+str(b['outcome']!='death')]+=1
        row={'seed':seed}
        for key,records in runs.items():
            q=records[seed]
            for field in ('outcome','wave','damage','income','wave17_hp','wallet'):
                row[key+'_'+field]=q[field]
            for field in ('combine','sell','lock','unlock'):
                row[key+'_'+field]=q['actions'].get(field,0)
        rows.append(row)
    with open(D/'paired.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    r.save(D/'summary.json',dict(results=summary,paired=pairs,training=train))
    print('verified',pairs,summary['joint64'])
    files=[*D.glob('*.py'),*D.glob('*.cpp'),*D.glob('*.h'),*D.glob('*.md'),*D.glob('common_arena/*.py'),
           *D.glob('trained/*.pt'),D/'trained/trained.json',D/'ref/live_rank.py',D/'ref/loud-pins.json',
           D/'source.json',D/'summary.json',D/'adapter-results.json',D/'paired.csv']
    files=[p for p in files if p.name not in ('paired_wave.py','checks.cpp','check.py')]
    with zipfile.ZipFile(D/'Loud-Shop-v4.zip','w',8) as z:
        for p in files:z.write(p,p.relative_to(D))
    with zipfile.ZipFile(D/'Loud-Shop-v4.zip') as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read('trained/'+k)).hexdigest()==h for k,h in meta['hashes'].items())
        assert all(z.read(str(p.relative_to(D)).replace(chr(92),'/'))==p.read_bytes() for p in files)
    print('verified offline package',len(files),r.digest(D/'Loud-Shop-v4.zip'))

if __name__=='__main__':main()
