"""Differential check of the frozen native combat bridge for Loud."""
from native import Lanes,finish_wave,r
from opening import Loud
from common_arena.battle import Battle
from copy import deepcopy
import random
def run():
    rows=[]
    lanes=Lanes(1)
    try:
        for w in (1,9,11,14,19,20):
            seed=8462000+w
            g=Loud(seed);b=g.build
            if w>1:
                b.weapons=[('weapon_smg',2)]*6
                b.stats.update(max_hp=65,speed=30,armor=9,dodge=11,attack_speed=37,crit_chance=10,lifesteal=10,ranged_damage=9,xp_gain=10,harvesting=-3*(w-1))
                g.battle=Battle(b,w,seed)
            ref=deepcopy(g);lanes.start(0,g.battle)
            rng=random.Random(seed)
            total=0.;i=0
            while True:
                if i%43==0:act=rng.randrange(9)
                status=lanes.forced([act])[0]
                total+=ref.step(act);i+=1
                assert bool(status)==bool(ref.waves),(w,i)
                row=lanes.result(0)
                px=ref.battle.player
                assert (row['hp'],row['maxhp'],row['damage'],row['income'],row['kills'])==(
                    px['health'],px['max_health'],ref.battle.damage,ref.battle.income,ref.battle.kills),(w,i)
                assert abs(row['x']-px['position']['x'])<1e-8 and abs(row['y']-px['position']['y'])<1e-8
                if status:break
            reward=finish_wave(g,row)
            assert abs(reward-total)<1e-8 and g.waves==ref.waves,(g.waves,ref.waves)
            assert (b.cash,b.bank,b.level,b.stats)==(ref.build.cash,ref.build.bank,ref.build.level,ref.build.stats)
            assert abs(b.xp-ref.build.xp)<1e-8
            rows.append([w,i,g.waves[-1]['outcome']])
            print('matched',rows[-1],flush=True)
    finally:lanes.close()
    r.save(r.CODE/'physics.json',dict(cases=rows,ticks=sum(a[1] for a in rows)))
if __name__=='__main__':run()
