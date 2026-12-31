import unittest
from arena_replay import onset, intervals, load, slash_gap

class ReplayTests(unittest.TestCase):
    def test_contact(self):
        self.assertEqual(onset(1,0,0,0,1,1),0)
        self.assertIsNone(onset(2,0,0,0,1,1))
        self.assertIsNone(onset(2,0,1,0,1,1))
        self.assertIsNone(onset(2,0,-1,0,1,.99))
        self.assertEqual(onset(-2,1,2,0,1,1),1)
        self.assertAlmostEqual(onset(2,0,-10,0,1,1),.1)

    def test_rotated_rectangle(self):
        f=dict(player=dict(position=dict(x=0,y=0),radius=1))
        self.assertAlmostEqual(slash_gap(f,dict(rotation=1.5707963267948966),(0,0,4,4,1)),-1)

    def test_recording(self):
        hits=[h for h in load("Nightmare-Dots","hits") if h["frames"][-1]["wave"]["number"]==10]
        self.assertEqual(sum(h["lost"] for h in hits),76)
        rows=list(intervals(hits))
        self.assertEqual(len(rows),len({(r["start"],r["end"]) for r in rows}))
        final=rows[-1]
        self.assertEqual(final["end"],10549)
        self.assertEqual(final["segment_ids"],"290619")
        self.assertAlmostEqual(final["segment_ms"],32.4,places=2)
        self.assertEqual(final["clock_ids"],"")

if __name__=="__main__":
    unittest.main()
