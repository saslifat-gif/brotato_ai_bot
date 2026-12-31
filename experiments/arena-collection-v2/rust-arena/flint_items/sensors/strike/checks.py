from motion_source import *
import gzip,json
from common_arena.encounters import reference
api.values.argtypes=[I,I,I,ct.c_double,P]
plans=reference(5)
def pair(k,w,b=0,pct=0):
    out=np.zeros(2,np.int32)
    assert not api.values(base.names.index(k),w,b,pct,out.ctypes.data)
    return tuple(map(int,out))
if __name__=='__main__':
    print('attack fixtures',api.attack_tests())
    for match in [46,44,45]:
        exact=total=0;diff=set()
        for line in gzip.open(ROOT.parent/f'trial-marathon/match-{match:03}/samples.jsonl.gz'):
            q=json.loads(line);w=q['wave']['number']
            if match!=46 and w!=17:continue
            for a in q['enemies']:
                k=a['id']
                if k not in plans[w]['templates']:continue
                v=a['max_health'],a['contact_damage']
                pred=pair(k,w)
                if v==pred or (w>=16 and v==pair(k,w,1)):exact+=1
                else:diff.add((k,w,v,pred))
                total+=1
        print(match,exact,total,sorted(diff)[:12])
    assert pair('pursuer',17)==(552,28) and pair('pursuer',17,1)==(1379,35)
    assert pair('pursuer',17,0,10)==(607,28)
    with torch.no_grad():
        ck,_=parent()
        net=make(training_stats(),ck)
        with session(net,learn=True) as e:
            batch=games(range(90510001,90510013))
            rows,_=e.combat(batch,1)
            for game,row in zip(batch,rows):
                game.log.append(dict(tiers=[1],**{k:int(row[k]) for k in ('ticks','income','bonus','kills','damage')}))
                g.f.r.finish_wave(game,row)
            base.menus(e,[v for v in batch if v.phase!='done'])
            move,shop=prior.arrays(e)
            loss,_,err=prior.losses(net,move,shop,torch.ones(len(batch),device='cuda'))
            assert torch.isfinite(loss) and err<.003
            print('Sampling OK',len(move[0]),len(shop[0]),'error',float(err))
