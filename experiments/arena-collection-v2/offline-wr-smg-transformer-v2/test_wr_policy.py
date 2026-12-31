"""The tests use the trained shop checkpoint, detached from the game."""
import unittest
from wr_policy import *

class CheckPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net=load()

    def test_signed_effect(self):
        for w in (1,5,7,10,12,18):
            for cost in (15,38):
                b=Build(w,(1,)*6,Counter(max_hp=20,armor=3,attack_speed=15,range=50,speed=5),Counter(),20)
                buy=simple_action(0,cost,False)
                buy['choice']['id']='item_test'
                opts=[buy,simple_action(16,0,False)]
                view=(b,80,0,5,False,opts)
                self.assertEqual(decide(self.net,view)[0],0)
                buy['choice']['effects'].append(dict(key='hp_start_next_wave',value=-100))
                self.assertEqual(decide(self.net,view)[0],1)
                opts.reverse()
                self.assertEqual(decide(self.net,view)[0],0)

    def test_buttons(self):
        gun=dict(id='weapon_smg_1',price=20,affordable=True,effects=[])
        a=dict(name='BuyButton',enabled=True,role='buy',id='/buy',choice=gun)
        leave=dict(id='/next',name='GoButton',role='next_wave',enabled=True)
        buttons=[dict(a,name='BanButton'),dict(a,choice=dict(gun,id='weapon_knife_1')),dict(a,enabled=False),dict(a,choice=dict(gun,price=50)),a,leave]
        s=dict(phase='shop',wave={'number':1},counters={'materials':40},ui={'actions':buttons},build=dict(character_id='character_well_rounded',items=[],weapons=[gun]))
        b=menu_view(s,Counter(max_hp=15),0,1)
        self.assertEqual(b[-1],[a,leave])
        self.assertEqual(decide(self.net,b)[0],0)
        self.assertEqual(menu_view(s,Counter(max_hp=15),0,1,{('/buy','weapon_smg_1',40)})[-1],[leave])

    def test_architecture(self):
        self.assertEqual(sum(p.numel() for p in self.net.parameters()),256667)
        self.assertEqual(len(self.net.blocks),2)
        self.assertTrue(all(isinstance(t,nn.TransformerEncoderLayer) for t in self.net.blocks))

if __name__=='__main__': unittest.main()
