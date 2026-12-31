"""Optional Windows CUDA regression. Does not start or interact with Brotato."""
from copy import deepcopy
import unittest

import gpu_speed as g


@unittest.skipUnless(g.torch.cuda.is_available(), 'CUDA required')
class PipelineTest(unittest.TestCase):
    @g.torch.inference_mode()
    def test_uneven_shards_and_early_exits(self):
        pins = g.run.check()
        m = g.move.Movement()
        seeds = list(range(75451001,75451011))
        draws = g.samples(seeds)
        cfg = g.opening(44,17)
        gpu = tuple(deepcopy(p).cuda() for p in m.pursuit)
        fast = g.torch.backends.mha.get_fastpath_enabled()
        try:
            g.torch.backends.mha.set_fastpath_enabled(False)
            piped = g.Engine(gpu,10,True,True)
            single = g.Engine(gpu,10,True)
        finally:
            g.torch.backends.mha.set_fastpath_enabled(fast)
        # Each half has five lanes for three planners. The two halves
        # terminate at different times; the last pending action still counts.
        check,expected,_ = g.roll(m,single,seeds,cfg,draws)
        with g.planners(m,pins,3) as owners:
            stats,rows,_ = g.roll(m,piped,seeds,cfg,draws,owners=owners)
        self.assertEqual(rows,expected)
        self.assertEqual(stats['movement_calls'],check['movement_calls'])
        self.assertGreater(stats['padded_rows'],0)
        self.assertNotEqual(max(r['ticks'] for _,r in rows[:5]),
                            max(r['ticks'] for _,r in rows[5:]))


if __name__=='__main__':
    unittest.main()
