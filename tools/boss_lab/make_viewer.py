from pathlib import Path
import csv,json,statistics
data={};summary={}
with open('evaluation.csv') as f: rows=list(csv.DictReader(f))
for wave in ('18','20'):
    for policy in ('base','small','large'):
        k=policy+wave
        frames=json.loads(Path(k+'.json').read_text())
        damage=hits=0
        for f in frames:
            damage+=f['hit'];hits+=f['hit']>0
            f['loss']=damage;f['hits']=hits
            for name in ('roll','risk','speed'): f.pop(name,None)
        data[k]=frames
        selected=[r for r in rows if r['wave']==wave and r['policy']==policy]
        assert len(selected)==256 and len(set(r['seed'] for r in selected))==256
        summary[k]=[sum(int(r['survived']) for r in selected),round(statistics.mean(int(r['damage']) for r in selected),2)]
Path('BossLab.html').write_text(Path('viewer.html').read_text().replace('/*LICENSE*/',Path('../../LICENSE').read_text()).replace('/*REPLAYS*/',json.dumps(data,separators=(',',':'))).replace('/*STATS*/',json.dumps(summary)))
