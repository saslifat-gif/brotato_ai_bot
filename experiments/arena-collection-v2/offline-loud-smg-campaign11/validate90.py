"""Evaluate a fixed configuration and check that seeds and game files match."""
from phase import *
def verify(name,style,count,start,engine=Phase):
    assert count>=64 and start>2000000
    data=D/'trials'/name
    before={p.name:r.digest(p) for p in (FAST/'common_arena').glob('*.py')}
    assert before==r.read(D/'source.json')
    assert (D/'combat.dll').read_bytes()==(FAST/'combat.dll').read_bytes()
    ids=set(range(start,start+count))
    assert not ids.intersection(r.read(r.D/'trained/trained.json')['train_seeds'])
    for folder in (D/'trials').glob('*/results.json'):
        m=r.read(folder)
        assert not ids.intersection(range(m['start'],m['start']+m['count']))
    test(name,[style],count,start,engine)
    wins=0;deaths=Counter()
    for seed in sorted(ids):
        q=r.read(data/(style.replace(':','-')+'-'+str(seed)+'.json'))
        assert q['seed']==seed and q['danger']==5 and q['match']==7 and q['character']=='character_loud' and q['cfg']==style
        assert all(all(k=='weapon_smg' for k,t in v['opening']['weapons']) for v in q['waves'])
        assert [w['wave'] for w in q['waves']]==list(range(1,len(q['waves'])+1))
        if q['outcome']=='death':deaths[len(q['waves'])]+=1
        else:
            assert len(q['waves'])==20 and q['outcome'] in ('timer_clear','boss_clear')
            wins+=1
    assert wins==r.read(data/'results.json')['metrics'][style]['wins']
    print('verified',name,style,wins,count,wins/count,dict(deaths),flush=True)
