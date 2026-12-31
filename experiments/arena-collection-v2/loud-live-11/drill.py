"""Policy search on saved wave openings, for tuning only. Retest end to end on fresh seeds."""
from phase import *
from common_arena.battle import Battle
from common_arena.economy import Market
from copy import deepcopy
STYLES.update(cruise=(0,4,18,5,1.35,1),dash=(0,3,26,8,1.1,1),
    shield=(0,3,13,9,1.75,1),outer=(0,4,34,6,1.4,1),arc=(.6,3,18,7,2.0,1),
    run=(0,6,23,4,1.7,1))
def init(q,w):
    g=Loud(q['seed'],20)
    b=g.build
    for e in q['waves'][:w-1]:
        wave=e['wave']
        level=b.level
        b.cash+=e['materials_picked_up'];b.experience(e['materials_picked_up'])
        b.bank=e['bank'];b.harvest()
        assert b.cash==e['cash']
        menu=Market(b,wave,g.seed,b.level-level,e['crates'])
        for a in q['events']:
            if a['wave']==wave:
                menu.act(a['action'])
                assert menu.events[-1]==a
        assert menu.phase=='done'
        if wave<w-1:b.stats.pop('hp_start_next_wave',None)
    g.battle=Battle(b,w,g.seed)
    assert q['builds'][w-1]==opening(g)
    assert json.loads(json.dumps(g.battle.opening))==q['waves'][w-1]['opening']
    return g
from opening import Loud
from tune import opening
variants=dict(old=(0,4,34,6,1.4,1),edge=(0,5,38,6,1.5,.88),strong=(0,5,56,7,1.5,.86),
    tight=(0,4,24,4,1,.51),far=(0,3,30,5,1.2,.95),direct=(0,3,48,3,1.3,.82),
    clear=(0,6,26,8,1.4,.80),fast=(0,4,70,5,1.3,.73))
@torch.no_grad()
def run(w,profiles,keys,folder='pilot',n=16):
    records=[r.read(f) for f in sorted((D/'trials'/folder).glob('*-*.json'))]
    records=[q for q in records if len(q['waves'])>=w and q['cfg'].split(':')[0] in profiles]
    records.sort(key=lambda q:(len(q['waves'])!=w,q['seed'],q['cfg']))
    states=[init(q,w) for q in records[:n]]
    trials=[]
    STYLES.update(keys)
    for game in states:
        for k in keys:
            g=deepcopy(game);g.cfg='test:'+k;trials.append(g)
    print('initialized',w,len(states),len(trials),flush=True)
    engine=Phase(len(trials),6,True)
    try:rows,_=engine.combat(trials,w)
    finally:engine.close()
    scores={}
    for i,k in enumerate(keys):
        selected=rows[i::len(keys)]
        scores[k]=[sum(s['status']==1 for s in selected)]+[round(statistics.mean(s[j] for s in selected),2) for j in ['damage','hp','kills','income']]
        print(k,scores[k],flush=True)
    r.save(D/f'drill{w}.json',scores)
if __name__=='__main__':
    run(14,['surge','guard','tempo'],variants)
    run(19,['surge','guard','tempo'],variants)
