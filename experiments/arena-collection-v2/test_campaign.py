import unittest
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from common_arena.campaign import Campaign, CampaignEnv, PHASES
from common_arena.economy import Build,Market,price,CHARACTERS
from common_arena.battle import Battle
from common_arena.campaign_check import branch, audit
from common_arena.records import TRAIN,TEST
from common_arena.run_campaign import INITIAL,load_policies,save


def card(name="",tier=0,base=15,**delta):
    return dict(id=name or "item_test",weapon=name,kind="weapon" if name else "item",
                tier=tier,base=base,offer_wave=1,locked=False,delta=Counter(delta))


class CampaignTests(unittest.TestCase):
    def test_offline_policy_roundtrip(self):
        with TemporaryDirectory() as d:
            for name,values in INITIAL.items():
                save(Path(d)/(name+".json"),values)
            self.assertEqual(load_policies(Path(d)),INITIAL)
            with self.assertRaises(FileExistsError):
                save(Path(d)/"movement.json",[])
            (Path(d)/"shop.json").write_text(json.dumps([1]*11+[float("nan")]))
            with self.assertRaises(ValueError):
                load_policies(Path(d))

    def test_supported_openings(self):
        builds=[Build(m) for m in TRAIN]
        self.assertEqual({b.character for b in builds},set(CHARACTERS))
        self.assertEqual({b.danger for b in builds},set(range(6)))
        with self.assertRaises(ValueError):
            Build(999)

    def test_tier_and_rounding(self):
        weapons=[("weapon_smg",0),("weapon_smg",3),("weapon_slingshot",2)]
        stats=Counter(ranged_damage=1,percent_damage=12,attack_speed=10)
        guns=Build.gun_stats(weapons,stats)
        self.assertEqual([g["damage"] for g in guns],[3,9,18])
        self.assertEqual([g["cooldown_frames"] for g in guns],[3,2,45])
        stats["attack_speed"]=-7
        self.assertEqual(Build.gun_stats(weapons,stats)[1]["cooldown_frames"],3)

    def test_purchase_changes_combat(self):
        b=Build(15)
        m=Market(b,1,0,0)
        before=b.guns()[0]
        m.cards=[card(ranged_damage=4,attack_speed=60,max_hp=6)]
        m.act(0)
        self.assertEqual(b.cash,30-price(15,1))
        opening=Battle(b,2,42).opening
        self.assertGreater(opening["damage"][0],before["damage"])
        self.assertLess(opening["periods"][0],before["cooldown_frames"])
        self.assertEqual(opening["max_hp"],21)
        with self.assertRaises(ValueError):
            m.act(0)

    def test_no_overspend_or_mutation(self):
        m=Market(Build(1),3,2,0)
        m.cards=[card(base=99)]
        old=deepcopy(m.build.__dict__)
        with self.assertRaises(ValueError):
            m.act(0)
        self.assertEqual(m.build.__dict__,old)
        self.assertFalse(m.events)
        m.build.cash=0
        with self.assertRaises(ValueError):
            m.act(4)

    def test_six_slots_and_manual_combination(self):
        b=Build(15)
        b.weapons*=6
        self.assertFalse(b.legal(card("weapon_slingshot")))
        b.grant(card("weapon_smg"))
        self.assertEqual(len(b.weapons),6)
        self.assertEqual(b.weapons.count(("weapon_smg",1)),1)
        b.combine(1)
        self.assertEqual(len(b.weapons),5)
        b.weapons=[("weapon_smg",3)]*6
        self.assertFalse(b.legal(card("weapon_smg",3)))
        self.assertFalse(Build(19).legal(card("weapon_smg")))

    def test_locks_and_rerolls(self):
        b=Build(15)
        b.stats["free_rerolls"]=1
        m=Market(b,1,5,0)
        c=m.cards[0]
        m.act(6)
        m.act(4)
        self.assertEqual(b.cash,30)
        self.assertEqual(m.cards[0],c)
        fee=m.fee
        m.act(4)
        self.assertEqual(b.cash,30-fee)
        m.act(5)
        n=Market(b,2,5,0)
        self.assertEqual(n.cards[0],c)
        self.assertEqual(n.cost(c),price(c["base"],1))
        self.assertTrue(c["locked"])

    def test_upgrade_crate_and_health_penalty(self):
        b=Build(15)
        m=Market(b,1,5,1,1)
        self.assertEqual(m.phase,"item_found")
        m.act(5)
        self.assertGreaterEqual(b.cash,30)
        cash=b.cash
        self.assertEqual(m.phase,"upgrade")
        m.act(0)
        self.assertEqual(b.cash,cash)
        self.assertEqual(m.phase,"shop")
        b.grant(card(max_hp=3,hp_start_next_wave=-100))
        self.assertEqual(Battle(b,2,8).start_hp,1)
        self.assertGreater(Battle(b,3,8).start_hp,1)

    def test_levels_and_wallet(self):
        b=Build(9)
        b.experience(16)
        self.assertEqual((b.level,b.stats["ranged_damage"],b.hp),(1,1,9))
        b=Build(1)
        self.assertEqual(b.harvest(),8)
        self.assertEqual((b.cash,b.stats["harvesting"]),(38,9))
        loud=Build(7)
        loud.harvest()
        self.assertEqual(loud.stats["harvesting"],-3)

    def test_held_out_separation(self):
        for match in TEST:
            with self.assertRaises(ValueError):
                Build(match)
        stats=sum((audit(m) for m in TEST),Counter())
        self.assertGreater(stats["paid_weapons"],0)
        self.assertGreater(stats["paid_rerolls"],0)
        self.assertGreater(stats["enabled_rows"],0)
        self.assertGreater(stats["zero_cost_weapon_attempts"],0)
        self.assertEqual(stats["enabled_price_matches"],stats["enabled_rows"])
        self.assertEqual(stats["fee_matches"],stats["paid_rerolls"])
        self.assertEqual(stats["false_blocks"],0)
        self.assertEqual(stats["blocked_zero_cost"],stats["zero_cost_weapon_attempts"])

    def test_counterfactual(self):
        rows=branch()
        a,b=rows["skip"]["wave"],rows["buy"]["wave"]
        self.assertEqual(a["opening"]["cash"]-b["opening"]["cash"],23)
        self.assertEqual(a["outcome"],"death")
        self.assertEqual(b["outcome"],"timer_clear")
        self.assertGreater(b["kills"],a["kills"])

    def test_observation_and_terminal(self):
        env=CampaignEnv(15,until=1)
        obs,_=env.reset(seed=2)
        self.assertTrue(env.observation_space.contains(obs))
        with self.assertRaises(ValueError):
            env.step(10)
        while env.game.battle.state["wave"]["time_left"]>.042:
            env.game.step(0)
        obs,reward,terminated,truncated,_=env.step(0)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(truncated)
        self.assertFalse(terminated)
        self.assertFalse(obs["mask"].any())

    def test_mask_across_phase_boundary(self):
        e=CampaignEnv(1)
        e.reset(seed=902)
        for _ in range(479):
            e.game.step(2)
        obs,*_=e.step(2)
        self.assertTrue(e.observation_space.contains(obs))
        self.assertIn(PHASES[obs["phase"]],("item_found","upgrade","shop"))
        self.assertTrue(obs["mask"].any())
        self.assertFalse(obs["combat"].any())

    def test_final_wave_cannot_start_another_shop(self):
        game=Campaign(15,7)
        game.battle=Battle(game.build,20,7)
        game.battle.world.horizon=1/24
        game.step(0)
        self.assertEqual(game.outcome,"timer_clear")
        with self.assertRaises(RuntimeError):
            game.step(0)

    def test_early_boss_clear_earns_full_wave(self):
        game=Campaign(15,7)
        battle=Battle(game.build,20,7)
        game.battle=battle
        battle.boss_kills=battle.bosses
        reward=game.step(0)
        self.assertEqual(game.outcome,"boss_clear")
        self.assertGreaterEqual(reward,7.)


if __name__=="__main__":
    unittest.main()
