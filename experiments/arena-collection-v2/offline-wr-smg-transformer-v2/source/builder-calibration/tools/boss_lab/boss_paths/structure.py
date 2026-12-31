"""Streamer shop rules on top of the frozen network. No new card slots."""
from shop import KEYS,NAMES,cards,shop_step
import random

def structured_visit(variant):
    assert variant in ('combined','build','save_pause','turrets')
    def visit(b,w,s,scale,levels,crates,choose):
        rng=random.Random(s*100+w)
        history=[]
        for _ in range(crates):
            k=rng.choice(KEYS);b.stats[k]+=cards[k];history.append('crate_'+k)
        for _ in range(levels):
            a=shop_step(b,w,scale,0,rng.sample(range(12),4),True,choose)
            history.append('free_'+NAMES[a])
        reserve=0
        if variant!='turrets' and len(b.weapons)==6:
            reserve=100 if 5<=w<=7 else 50 if 8<=w<=16 else 0
        # The wallet shown to the network is spendable cash. Restore the held amount once.
        held=min(reserve,b.cash);b.cash-=held
        try:
            for roll in range(9):
                weapon=rng.random() < (.65 if w<=3 else .35)
                tier=1+int(rng.random()<min(.55,.03*w))+int(rng.random()<max(0,(w-10)*.02))
                page=rng.sample(range(12),4-int(weapon))
                if weapon:page.append(11+tier)
                # Independent offer flag avoids reordering the regular draw stream.
                offer=random.Random(s*10000+w*100+roll).random()<.60
                armor=KEYS.index('armor')
                if variant!='save_pause' and offer and armor in page and w>=4:
                    page.remove(armor)
                    cost=round(1.4*(18+4*w)*scale)
                    if len(b.weapons)==6 and b.stats['damage_turrets']<4 and b.cash>=cost:
                        b.cash-=cost
                        b.stats['damage_turrets']+=1
                        b.stats['armor']+=2
                        history.append('turret')
                while True:
                    a=shop_step(b,w,scale,roll,page,False,choose)
                    history.append(NAMES[a])
                    if a==16:return history
                    if a==15:break
                    page.remove(a)
            raise RuntimeError('shop did not exit')
        finally:
            assert b.cash>=0
            b.cash+=held
    return visit
