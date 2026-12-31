import unittest
from live_rank import RollLedger,can_buy,rank
from collections import Counter
from types import SimpleNamespace as NS

class ShopTests(unittest.TestCase):
    def setUp(self):
        self.ledger=RollLedger()
    def page(self,requests,card,cash,grant=2,wave=16,save=None):
        bunny=dict(id='item_dangerous_bunny',effects=[dict(key='free_rerolls',value=1)])
        state=dict(wave=dict(number=wave),counters=dict(materials=cash),
                   build=dict(items=[bunny]*grant,weapons=[]),
                   ui=dict(actions=[dict(name='BuyButton',id='slot1',choice=dict(id=card))]))
        return self.ledger.observe(state,requests,save)[:2]
    def test_delayed_and_stale(self):
        stale=dict(paid=0,free=2,wave=16)
        self.assertEqual(self.page(0,'a',1979),(0,2))
        self.assertEqual(self.page(1,'a',1979),(0,2))
        self.assertEqual(self.page(1,'b',1979,save=stale),(0,1))
        self.assertEqual(self.page(1,'b',1979,save=stale),(0,1))
        self.assertEqual(self.page(2,'c',1979),(0,0))
        self.assertEqual(self.page(3,'d',1961,save=stale),(1,0))
        self.assertEqual(self.page(3,'d',1961),(1,0))
        self.assertEqual(self.page(4,'e',1937),(2,0))
        self.assertEqual(self.page(0,'f',2250,wave=17),(0,2))
    def test_no_free_rolls(self):
        self.assertEqual(self.page(0,'a',110,0),(0,0))
        self.assertEqual(self.page(1,'a',110,0),(0,0))
        self.assertEqual(self.page(2,'b',92,0),(1,0))
    def test_buy_and_resume(self):
        self.assertEqual(self.page(0,'a',200,0),(0,0))
        self.assertEqual(self.page(0,'b',150,1),(0,1))
        self.assertEqual(self.page(1,'c',150,1),(0,0))
        self.assertEqual(self.page(0,'a',130,1,save=dict(paid=3,free=0)),(3,0))
        self.assertEqual(self.page(0,'a',210,wave=17,save=dict(wave=16,paid=3,free=0)),(0,2))
    def test_no_drain_or_wrong_tier(self):
        self.assertFalse(can_buy([3]*6,6,1,{}))
        self.assertFalse(can_buy([4]*6,6,4,{}))
        self.assertTrue(can_buy([3]*6,6,3,{}))
        self.assertFalse(can_buy([],6,0,{'lose_hp_per_second':1}))
    def test_skip_unknown_and_cap_paid_search(self):
        m=NS(wave=16,phase='shop',paid=7,fee=60,build=NS(effective=Counter,cash=2000,weapons=[3]*6),
             cards=[dict(weapon=False,delta=Counter(),price=150)],cost=lambda c:c['price'])
        self.assertEqual(rank(m,[0,4,5],[3,4,-2],'burst'),5)
        m.fee=0
        self.assertEqual(rank(m,[0,4,5],[3,4,-2],'burst'),4)
if __name__=='__main__':unittest.main()
