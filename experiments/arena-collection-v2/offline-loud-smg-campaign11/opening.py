"""Compose a Loud starting build and a D5 SMG opening using verified training inputs."""
from runner import Campaign
from common_arena.economy import Build
from common_arena.battle import Battle
from common_arena.encounters import reference,schedule,REFERENCES
from copy import deepcopy
class Loud(Campaign):
    def __init__(self,seed,until=20):
        super().__init__(7,seed,until)
        b=self.build
        source=Build(23)
        assert b.character=='character_loud' and b.weapons==[('weapon_slingshot',0)]
        assert source.danger==5 and source.weapons==[('weapon_smg',0)]
        assert b.hp==10 and b.cash==30 and b.stats['speed']==0 and b.stats['harvesting']==0
        assert b.stats['percent_damage']==30 and b.stats['number_of_enemies']==50 and b.periodic['harvesting']==-3
        b.weapons=source.weapons.copy()
        b.danger=source.danger
        self.battle=Battle(b,1,seed)
        assert self.battle.opening['damage']==[4] and self.battle.opening['hp']==10 and self.battle.opening['speed']==450
    def describe(self):
        return dict(super().describe(),character_source=7,weapon_danger_source=23,encounter_source=REFERENCES[5])
def audit():
    g=Loud(10003);b=deepcopy(g.build)
    assert REFERENCES[b.danger]==21
    a=[]
    for w in range(1,21):
        plan=reference(5)[w]
        plain,extra=[schedule(plan,g.seed,w,x) for x in [0,50]]
        assert len(extra)>len(plain)
        assert len(Battle(deepcopy(b),w,g.seed).spawns)==len(extra)
        assert sum(e[1]['is_boss'] for e in plain)==sum(e[1]['is_boss'] for e in extra)
        a.append([w,len(plain),len(extra)])
    b.harvest();assert (b.cash,b.stats['harvesting'])==(30,-3)
    b.harvest();assert (b.cash,b.stats['harvesting'])==(27,-6)
    assert g.battle.state['combat']['character_id']=='character_loud'
    return dict(danger=5,character=b.character,starting=g.battle.opening,harvesting=[0,-3,-6],enemy_counts=a)
