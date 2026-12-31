"""Offline Loud shop and C++ effect checks."""
from collections import Counter
from opening import Loud, audit, Battle
from common_arena.economy import Market, catalog, ACTIONS
from native import Lanes


def check():
    audit()
    pool = catalog()['shop']
    cards={c['id']:dict(c,locked=False,offer_wave=10) for _,c in pool}
    print('offers:',len(pool),{k:sum(c['id']==k for _,c in pool) for k in ('item_torture','item_handcuffs','item_blood_donation')})
    b=Loud(10004).build
    b.cash=1000
    b.weapons*=6
    m=Market(b,10,19,0)
    m.cards=[cards[k] for k in ('item_handcuffs','item_torture','weapon_smg_3','weapon_smg_1')]
    assert ACTIONS==22 and not m.mask()[2] and m.mask()[3]
    m.act(10);assert len(b.weapons)==5 and m.mask()[2]
    m.act(2);assert len(b.weapons)==6 and b.weapons[-1][1]==2
    cash=b.cash; m.act(21);assert len(b.weapons)==5 and b.cash==cash+39
    m.act(6);m.act(4);assert m.cards[0]['locked'] and m.cards[0]['id']=='item_handcuffs'
    m.act(5);m=Market(b,11,19,0);assert m.cards[0]['id']=='item_handcuffs' and m.cards[0]['locked']
    m.act(6);assert not m.cards[0]['locked'] and m.events[-1]['role']=='unlock'
    b.stats['max_hp']=38;m.act(0);b.stats['max_hp']=84
    assert b.hp==38 and b.effective()['max_hp']==38 and b.stats['ranged_damage']==8
    assert not b.legal(cards['item_handcuffs'])
    b.grant(cards['item_torture']);b.stats.update(lifesteal=100,hp_regeneration=90)
    lane=Lanes(1)
    try:
        for drain in (0,1):
            if drain:b.grant(cards['item_blood_donation'])
            battle=Battle(b,11,18);battle.spawns.clear();battle.player['health']=12;lane.start(0,battle)
            for t in range(1,49):
                lane.forced([0]);battle.advance(0)
                assert lane.result(0)['hp']==battle.player['health']==12+t//24*(5-drain)
        b.weapons.clear();battle=Battle(b,11,17);lane.start(0,battle);lane.forced([0]);assert lane.result(0)['hp']==38
    finally:lane.close()
    print('PASS: opening, manual merge, buy, sale, lock, reroll, carry, unlock, 38/84 HP, Torture, drain, unarmed')

if __name__=='__main__':check()
