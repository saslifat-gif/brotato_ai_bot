"""Cross-language checks using the fitted profile. No game/controller launch."""
import unittest
import hashlib
from arena import Wave,PROFILE,schedule,opening
from fit import checked,TRAIN,HOLDOUT

class Integration(unittest.TestCase):
    def test_sources(self):
        self.assertNotIn(HOLDOUT,TRAIN)
        for n in TRAIN:
            data=checked(n)/'samples.jsonl.gz'
            self.assertEqual(hashlib.sha256(data.read_bytes()).hexdigest(),PROFILE['fit_sources'][str(n)])

    def test_roster(self):
        from fit import population
        f=dict(counters=dict(kills=9,roster_count=114),enemies=[{}]*64)
        self.assertEqual(population(f),123)
        del f['counters']['roster_count']
        self.assertEqual(population(f),73)

    def test_schedule(self):
        self.assertEqual(len(PROFILE['waves']),20)
        for w in range(1,21):
            for tag in PROFILE['waves'][str(w)]['variants']:
                a=schedule(100,w,35,tag)
                self.assertEqual(a,schedule(100,w,35,tag))
                self.assertTrue(a[1])
                self.assertEqual(sum(row[7] for row in a[1]),2 if w==20 else 0)
                with Wave(100,w,dict(max_hp=50,number_of_enemies=35),
                          [dict(id='weapon_smg',damage=15,range=430,cooldown_frames=3,
                                crit_chance=.1,crit_damage=1.5)],variant=tag) as env:
                    for i in range(60):env.step(1)
                    self.assertEqual(env.result()['ticks'],60)

    def test_determinism_and_boundary(self):
        start=opening(44,17)
        with Wave(154,17,**start) as a, Wave(154,17,**start) as b:
            self.assertEqual(a.state()['player']['health'],73)
            self.assertNotIn('events',a.state())
            with self.assertRaises(ValueError):a.step(9)
            for i in range(1440):
                action=(i//18)%9
                status=a.step(action)
                self.assertEqual(status,b.step(action))
                if status:break
            self.assertEqual(a.result(),b.result())
            self.assertIn(status,(1,2))
            with self.assertRaises(RuntimeError):a.step(0)
        with self.assertRaises(RuntimeError):a.state()

    def test_effective_hp_cap(self):
        with Wave(777,17,**opening(45,17)) as a:
            self.assertEqual(a.state()['player']['max_health'],38)
            self.assertEqual(a.cfg[22],1)
            self.assertEqual(a.state()['combat']['weapon_range'],405)

if __name__=='__main__':unittest.main()
