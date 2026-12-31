"""Summarize full campaigns. Track survivorship at each milestone."""
from pathlib import Path
from collections import Counter
import hashlib,json,csv,sys,math,statistics as st,zipfile
D=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(name,style):
    folder=D/'trials'/name;meta=read(folder/'results.json')
    rows=[]
    for seed in range(meta['start'],meta['start']+meta['count']):
        q=read(folder/(style.replace(':','-')+'-'+str(seed)+'.json'))
        assert q['seed']==seed and q['cfg']==style and q['danger']==5 and q['match']==7 and q['character']=='character_loud'
        waves=q['waves']
        w=len(waves);won=int(q['outcome'] in ('timer_clear','boss_clear'))
        assert (won and w==20) or q['outcome']=='death'
        rec=dict(experiment=name,policy=style,seed=seed,outcome=q['outcome'],wave=w,win=won,bosses=waves[-1]['bosses_killed'] if w==20 else 0,
                 materials=sum(z['materials_picked_up'] for z in waves),steps=q['steps'])
        for i in (8,10,11,14,19):
            rec[f'materials_through_{i}']=sum(t['materials_picked_up'] for t in waves[:i]) if w>i or (w==i and won) else None
            rec[f'damage_{i}']=waves[i-1]['damage_taken'] if w>=i else None
        rows.append(rec)
    wins=sum(r['win'] for r in rows);n=len(rows)
    assert wins==meta['metrics'][style]['wins']
    z=1.959964;p=wins/n;den=1+z*z/n;center=(p+z*z/(2*n))/den
    margin=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    report=dict(n=n,wins=wins,pct=round(100*p,3),wilson95=[round(100*(center+k*margin),2) for k in (-1,1)],
        outcomes=Counter(r['outcome'] for r in rows),losses=Counter(r['wave'] for r in rows if not r['win']),
        both=sum(r['bosses']==2 for r in rows),seconds=round(meta['seconds'],1))
    for k in rows[0]:
        if k.startswith('materials_through') or k.startswith('damage'):
            a=[row[k] for row in rows if row[k]!=None]
            if a:report[k]=[len(a),round(st.mean(a),2)]
    return rows,report
def export(names):
    rows=[];report={}
    for name in names:
        report[name]={}
        for style in read(D/'trials'/name/'results.json')['metrics']:
            data,sub=summarize(name,style)
            rows.extend(data);report[name][style]=sub
    with (D/'campaigns.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (D/'summary.json').write_text(json.dumps(report,indent=2))
    print(report[names[-1]],flush=True)
if __name__=='__main__':export(sys.argv[1:])
