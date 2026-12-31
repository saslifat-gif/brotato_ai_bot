from drill import *
import random
settings=dict(direct=(0,3,48,3,1.3,.82),clear=(0,6,26,8,1.4,.8),
    medium=(0,4,28,5,1.25,.64),small=(0,3,24,4,1,.50),
    inside=(0,3,25,4,1.1,.36),fast=(0,5,56,5,1.2,.60),
    safe=(0,4,45,4,1.25,.72),short=(0,4,43,6,1.3,.46))
@torch.no_grad()
def compare(folder,w):
    records=[r.read(f) for f in sorted((D/'trials'/folder).glob('*-*.json'))]
    records=[q for q in records if len(q['waves'])>=w]
    fail=[q for q in records if len(q['waves'])==w]
    rest=[q for q in records if len(q['waves'])>w]
    gen=random.Random(192);gen.shuffle(fail);gen.shuffle(rest)
    group=fail[:12]+rest[:16-len(fail[:12])]
    states=[init(q,w) for q in group]
    print(w,'openings',len(states),len(fail[:12]),flush=True)
    trials=[];STYLES.update(settings)
    for game in states:
        for k in settings:
            g=deepcopy(game);g.cfg='test:'+k;trials.append(g)
    engine=Phase(len(trials),6,True)
    try:rows,_=engine.combat(trials,w)
    finally:engine.close()
    scores={}
    for i,k in enumerate(settings):
        a=rows[i::len(settings)]
        scores[k]=[sum(s['status']==1 for s in a)]+[round(statistics.mean(s[j] for s in a),1) for j in ['damage','hp','kills','income']]
        print(k,scores[k],flush=True)
    r.save(D/f'compare{w}.json',scores)
if __name__=='__main__':
    compare('sweep',14)
    compare('sweep',19)
