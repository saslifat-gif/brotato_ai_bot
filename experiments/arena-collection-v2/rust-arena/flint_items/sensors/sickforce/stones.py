"""Check whether the resource floor matters for Slingshot too, frozen weights."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'sicksling'))
from improve import Engine,init,RUN,ROOT,r,record,transfer,sha,m,summary,audit
import force
def main():
    init()
    assert m is force.m
    m.flags=force.flags
    source=RUN/'batch-01/joint.pt'
    assert sha(source)==r.read(RUN/'training.json')[0]['hash']=='ea2aca16822424a370046e3262b842a3a77c77cff05e23354f52a83c445e13aa'
    ids=list(range(95510001,95510065))
    out=ROOT/'runs/sling-force-95510001'
    out.mkdir(exist_ok=False)
    r.save(out/'manifest.json',dict(source=sha(source),evaluator=sha(Path(__file__)),force=sha(D/'force.py'),profiles=sha(D/'profiles.py'),seeds=ids,mpc=False,fallback=False,updates=0))
    class Compare(Engine):
        def wave(self,games,w,learn):
            if w==1:
                for i,g in enumerate(games):g.build.mode='legacy' if i<len(ids) else 'corrected'
            battles=[g.battle for g in games]
            n=super().wave(games,w,learn)
            for g,b in zip(games,battles):
                g.log[-1].update(kb=5+b.force[0],applied_kb=5+b.force[1])
                assert g.build.mode=='legacy' or 5+b.force[1]>=0
            return n
    e=Compare(128);e.default='hybrid';transfer(e.parts,r.weights(source))
    try:
        start=e.count()
        games=e.play(ids*2,'SLING',False)
        rows=audit(e,games,start)
        results={}
        for k,z in [('legacy',rows[:64]),('corrected',rows[64:])]:
            assert [x['seed'] for x in z]==ids
            r.save(out/(k+'.json'),z)
            q=summary(z)
            q['affected']=sum(any(w['kb']<0 for w in g['waves']) for g in z)
            results[k]=q
            print(k,'W6 W9 W11 W17 wins affected',*[q[t] for t in ('w6','w9','w11','w17','wins','affected')],flush=True)
        for before,after in zip(rows[:64],rows[64:]):
            for x,y in zip(before['waves'],after['waves']):
                if x['kb']<0:break
                assert x==y
        r.save(out/'summary.json',results)
    finally:e.close()
if __name__=='__main__':main()
