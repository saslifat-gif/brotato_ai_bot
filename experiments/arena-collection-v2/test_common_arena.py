import copy
import unittest
from math import hypot
import numpy as np
from common_arena.records import TRAIN, TEST, CALIBRATE, starts, snapshot, read, scenario, windows
from common_arena.env import CommonArena
from common_arena.export import menus, target, schedule, rollout, recorded_labels
from common_arena.benchmark import score
from common_arena.audit import overlap
from random import Random
from common_arena.motion import STEP, xy
from common_arena.world import World, vector


def body(x, y, u=0, v=0, radius=15, **kwargs):
    return dict(position=vector(x,y), velocity=vector(u,v), radius=radius, size_known=True,
                shape="circle", **kwargs)


def empty():
    return dict(player=body(200,200,radius=21,health=10,max_health=10),
                arena=dict(width=800,height=600), counters=dict(materials=0),
                combat=dict(move_speed=480, weapons=[]), wave=dict(number=1,time_left=5),
                enemies=[],projectiles=[],attack_indicators=[],pickups=[])


class CommonTests(unittest.TestCase):
    def test_delay_and_diagonal(self):
        w = World(empty())
        w.advance(6)
        x,y = xy(w.state["player"])
        self.assertAlmostEqual(hypot(x-200,y-200),480/60)
        self.assertAlmostEqual(x-200,200-y)

    def test_slide(self):
        f = empty()
        f["player"]["position"] = vector(25,37)
        w = World(f)
        w.advance(7)
        x,y = xy(w.state["player"])
        self.assertEqual(x,24)
        self.assertGreater(y,37)

    def test_bullet_sweep(self):
        f = empty()
        f["projectiles"] = [body(150,200,2400,hostile=False)]
        self.assertIsNone(World(f).advance(0)["contact"])
        f["projectiles"][0]["hostile"] = True
        self.assertEqual(World(f).advance(0)["contact"],"projectiles")

    def test_dash_and_pursuit(self):
        f = empty()
        chase = body(100,250,300,id="chaser",movement_type="follow_target")
        dash = body(100,150,900,id="horned_charger",movement_type="follow_target",is_charging=True)
        f["enemies"] = [chase,dash]
        w = World(f)
        w.advance(0)
        a,b = w.state["enemies"]
        self.assertLess(xy(a)[1],250)
        self.assertEqual(xy(b)[1],150)

    def test_warning_window(self):
        f = empty()
        f["attack_indicators"] = [dict(position=vector(200,200), shape="rectangle",
            time_to_activate=.05, duration=.03, width=24, height=20, rotation=.3,
            slash_frames=[[.05,200,200,12,10],[.08,200,200,12,10]])]
        w = World(f)
        self.assertIsNone(w.advance(0)["contact"])
        self.assertEqual(w.advance(0)["contact"],"warning")
        self.assertEqual(w.state["attack_indicators"],[])

    def test_material_once_and_truncation(self):
        f = empty()
        f["pickups"] = [body(200,200,category="material")]
        original = copy.deepcopy(f)
        w = World(f)
        self.assertEqual(sum(w.advance(0)["materials_touched"] for _ in range(24)),1)
        self.assertAlmostEqual(w.elapsed,1)
        self.assertEqual(f,original)
        self.assertEqual(w.state["counters"]["materials"],0)
        with self.assertRaises(RuntimeError):
            w.advance(1)

    def test_targets_differ(self):
        f = empty()
        f["enemies"] = [body(270,200)]
        self.assertLess(target(f,4,[STEP]*6)[0],0)
        self.assertGreater(target(f,3,[STEP]*6)[0],0)

    def test_horizon_and_schedule(self):
        for seed in range(10):
            cadence = schedule(Random(seed))
            self.assertAlmostEqual(sum(cadence),1.)
            profile = rollout(empty(),0,cadence)
            self.assertTrue({.25,.5,1.}.issubset(profile))
        w = World(empty(),horizon=.25)
        for _ in range(6):
            w.advance(3)
        self.assertTrue(w.done)
        self.assertAlmostEqual(w.elapsed,.25)
        with self.assertRaises(ValueError):
            World(empty(),horizon=1.1)

    def test_crowd_spacing_preserves_damage_radius(self):
        f = empty()
        f["enemies"] = [body(x,200,id="baby_alien") for x in (50,84)]
        w = World(f)
        w.advance(0)
        a,b = w.state["enemies"]
        self.assertGreater(xy(b)[0]-xy(a)[0],40)
        self.assertEqual(a["radius"],15)

    def test_causal_history(self):
        f = empty()
        p = empty()
        p["applied"] = 4
        p["wave"]["time_left"] += .04
        f["applied"] = 7
        start = scenario([p],f)
        self.assertNotIn("applied",start.state)
        w = World(start)
        w.advance(0)
        self.assertGreater(xy(w.state["player"])[0],200)
        p["wave"]["number"] = 2
        w = World(f,past=[p])
        w.advance(0)
        self.assertEqual(xy(w.state["player"])[0],200)

    def test_cooldown_does_not_erase_imminent_threat(self):
        f = empty()
        f["enemies"] = [body(229,200,id="baby_alien",health=3)]
        f["combat"]["weapons"] = [dict(id="weapon_smg",range=300,damage=5,cooldown_frames=5)]
        w = World(f)
        w.advance(0)
        self.assertTrue(overlap(w.state))
        for _ in range(10):
            w.advance(0)
        self.assertFalse(overlap(w.state))
        self.assertFalse(w.observation()["enemies"])
        self.assertEqual(len(w.state["enemies"]),1)
        self.assertNotIn("dead",f["enemies"][0])

    def test_locked_heading_on_delayed_dash(self):
        f = empty()
        o = body(100,300,id="charger",runtime_id="a",is_charging=True,
                 charge_direction=vector(1,0),movement_type="follow_target")
        f["enemies"] = [o]
        p = copy.deepcopy(f)
        p["wave"]["time_left"] += .06
        p["enemies"][0]["charge_direction"] = vector(0,0)
        w = World(f,past=[p])
        for _ in range(6):
            w.advance(0)
        self.assertEqual(xy(w.state["enemies"][0]),(100,300))
        for _ in range(6):
            w.advance(0)
        x,y = xy(w.state["enemies"][0])
        self.assertGreater(x,140)
        self.assertEqual(y,300)

    def test_native_labels_are_separate(self):
        prefix,frames = next(windows(9,prefix=True))
        h = scenario(prefix,frames[0])
        labels = recorded_labels([(3,frames)])
        self.assertEqual(labels["offset"].tolist(),[0,len(frames)-1])
        self.assertEqual(labels["row"].tolist(),[3])
        self.assertEqual(bool(labels["overlap"][-1]),overlap(frames[-1]))
        self.assertFalse(set(labels)&set(h.state))
        self.assertTrue(all(p["wave"]["time_left"]>h.state["wave"]["time_left"] for p in h.past))

    def test_thresholds_are_strict(self):
        data = {"player_v2":[5], "enemies_v2":[10], "projectiles_v2":[5],
                "overlap_v2":[(True,True)]*19+[(True,False)]+[(False,False)]*49+[(False,True)]}
        self.assertFalse(any(score(data,"v2")["excellent"].values()))

    def test_partitions(self):
        self.assertFalse(set(TRAIN)&set(TEST))
        self.assertTrue(set(CALIBRATE)<=set(TRAIN))
        for m in TEST:
            with self.assertRaises(ValueError):
                starts(m,0)
            with self.assertRaises(ValueError):
                next(menus(m))

    def test_training_inputs(self):
        f = next(read(1,"samples"))
        state = snapshot(f)
        self.assertFalse(set(state)&{"applied","requested","source","tick","projectile_paths"})
        row = next(menus(1))
        self.assertNotIn("selected_index",row["observation"])
        self.assertTrue(all("pressed" not in a for a in row["observation"]["actions"]))

    def test_gym(self):
        from gymnasium.utils.env_checker import check_env
        states = [snapshot(next(read(m,"samples"))) for m in (1,7,9,15,19)]
        env = CommonArena(states)
        check_env(env, skip_render_check=True)
        for i in range(len(states)):
            x,_ = env.reset(seed=172,options=dict(index=i))
            self.assertEqual(x.shape,(1512,))
            self.assertTrue(env.observation_space.contains(x))
            a = env.step(8)
            env.reset(seed=172,options=dict(index=i))
            b = env.step(8)
            np.testing.assert_equal(a[0], b[0])
            self.assertEqual(a[1:],b[1:])


if __name__ == "__main__":
    unittest.main()
