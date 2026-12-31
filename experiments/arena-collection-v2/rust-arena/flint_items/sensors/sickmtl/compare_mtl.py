"""Evaluation only. Counts in policy DLLs live for the process, not the Engine."""
from arena_mtl import *
from math import comb
OUT=ROOT/'runs/sick-mtl-paired-94310001'
def paired():
    init()
    assert r.read(RUN/'manifest.json')['pins']==pins()
    ids=list(range(94310001,94310065))
    ck,=r.read(RUN/'training.json')
    path=RUN/'batch-01/joint.pt'
    assert sha(path)==ck['hash']
    out=OUT;out.mkdir(exist_ok=False)
    counters={}
    r.save(out/'manifest.json',dict(checkpoint=ck['hash'],source=SHA,script=sha(Path(__file__)),seeds=ids,optimizer_updates=0))
    arms=[]
    for key in ('parent','large'):
        if (RUN/'STOP').exists():return
        e=Engine(64,student=key=='large')
        try:
            if e.student:transfer(e.parts,r.weights(path))
            start=e.count()
            rows=[record(g) for g in e.play(ids,'PAIRED '+key,False)]
            assert [x['seed'] for x in rows]==ids and not e.override
            q=metrics(rows)
            end=e.count()
            counters[key]=dict(start=start,end=end,delta=end-start)
            assert end-start==q['policy_calls']==sum(z['ticks'] for z in rows)
            print('counter check',key,counters[key],flush=True)
            r.save(out/(key+'.json'),rows);arms.append(rows)
            print('PAIRED',key,q,flush=True)
        finally:e.close()
    summary=dict(counters=counters,parent=metrics(arms[0]),large=metrics(arms[1]),mpc=False,fallback=False,optimizer_updates=0,checkpoint=ck['hash'])
    for key,fn in [('wins',lambda x:x['outcome']!='death'),('w11',lambda x:x['wave']>11),('w17',lambda x:x['wave']>17)]:
        plus=sum(fn(b) and not fn(a) for a,b in zip(*arms))
        minus=sum(fn(a) and not fn(b) for a,b in zip(*arms))
        n=plus+minus
        summary[key]=dict(gained=plus,lost=minus,p=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n))
    r.save(out/'summary.json',summary)
    print('PAIRED COMPLETE',summary['wins'],'| no deployment',flush=True)


if __name__=='__main__':paired()
