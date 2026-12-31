import market as m
from collections import Counter

def tests():
    m.lib.tests.argtypes=[];m.lib.tests.restype=m.ct.c_int
    code=m.lib.tests()
    assert not code,code
    g=m.game(85730001,False,None)
    b=g.build
    for k in ('anvil','community_support','giant_belt','hunting_trophy'):
        card=m.ALL['item_'+k]
        assert not b.legal(card)
        b.apply(card)
    assert b.effective()['community']==1 and b.effective()['armor']==-2
    assert b.stats['gold_on_crit_kill']==33 and b.stats['giant_crit_damage']==10
    b.harvest();assert b.weapons==[(m.FLINT,1)]
    b.weapons=[(m.FLINT,3)]*6
    b.harvest();assert b.stats['armor']==0
    for name in ('cute_monkey','metal_detector','bloody_hand','mammoth'):
        b.grant(m.ALL['item_'+name])
    assert b.stats['heal_when_pickup_gold']==8 and b.stats['chance_double_gold']==5
    assert b.stats['drain']==1 and b.stats['lifesteal']==10
    assert b.effective()['percent_damage']==30-5-8+20 and b.stats['melee_damage']==20
    assert not b.legal(m.ALL['item_bloody_hand'])
    assert len(m.CAT['upgrades'])==64 and all(len(m.POOL['upgrade',i])==16 for i in range(4))
    for c in m.CAT['upgrades']:
        g=m.game(85730002,False,None)
        x=c['effects'][0];prior=g.build.stats[x['key']]
        g.build.grant(m.convert(c))
        assert g.build.stats[x['key']]==prior+x['value']
    for w in range(1,20):
        g=m.game(85730003,False,None)
        for i in range(10):
            for levels,crates in ((1,0),(0,1),(0,0)):
                obj=m.Market(g.build,w,85730500+i,levels,crates)
                assert not set(g.build.offers).intersection(m.SUMMARY['locked'])
                assert len(m.offers(obj)[0])
    print('Mechanics passed | 10 native checks | 8 guide items | 64 upgrades | 570 menu pages',flush=True)

if __name__=='__main__':
    m.install()
    tests()
    e=m.sw.Engine(12,3,{'loud':m.t.SOURCE})
    try:
        games=[m.game(85730200+i,False,None) for i in range(12)]
        with m.t.torch.no_grad():
            for w in range(1,5):
                rows,_=e.combat(games,w)
                for x,q in zip(games,rows):m.f.r.finish_wave(x,q)
                games=[g for g in games if g.phase!='done']
                m.f.r.menus(e,games)
                print('smoke',w,len(games),sum(g.build.totals['materials'] for g in games))
    finally:e.close()
