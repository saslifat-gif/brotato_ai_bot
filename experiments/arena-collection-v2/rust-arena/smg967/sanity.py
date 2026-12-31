"""Verify frozen-model parity, seeds, counters and load pins before validation."""
from validate_heads import *
def main():
    init()
    assert len(V)==256 and len(TEST)==1000 and len(set(V+TEST))==1256
    print('Head pins',check()['models'])
    for key in CANDIDATES:
        net=frozen(key)
        e=Experiment(net,12)
        try:
            rows=e.play([(97210001+i,ARMS.index(key)) for i in range(12)],0,2)
            assert all(g['character']=='sick' and g['waves'][0]['tiers']==[1] for g in rows)
            assert e.delta<.003 and not e.taps
            q=score(rows)
            assert q['calls']==e.calls and q['shops']==e.shops
            print('Verified',key,'parity',e.delta,'params',sum(p.numel() for p in net.parameters()),flush=True)
        finally:e.close()
if __name__=='__main__':main()
