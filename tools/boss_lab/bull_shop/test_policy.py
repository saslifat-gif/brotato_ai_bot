from collections import Counter
from types import SimpleNamespace
import unittest
from collect import POOL, ns
from play_shop import HERE, Student, load, torch


class TestPolicy(unittest.TestCase):
    def test_student(self):
        torch.set_num_threads(1)
        if (HERE / "bull_shop.pt").exists():
            Student.net = load(HERE / "bull_shop.pt")
        else:
            from policy import Trader

            torch.manual_seed(9823)
            Student.net = Trader().eval()
        self.assertEqual(sum(p.numel() for p in Student.net.parameters()), 256025)
        old = ns.OfflineMenu
        try:
            ns.OfflineMenu = Student

            def play():
                b = SimpleNamespace(
                    items=Counter(),
                    stats=Counter(max_hp=30, hp_regeneration=15, armor=10),
                    cash=0,
                )
                shop = ns.Shop(POOL, 5)
                for wave in range(1, 20):
                    b.cash += 18 * wave
                    start = b.cash
                    n = len(shop.events)
                    shop.visit(b, wave, 986432, 1, int(wave % 4 == 0))
                    events = shop.events[n:]
                    self.assertEqual(events[-1][1], "next_wave")
                    self.assertLessEqual(len(shop.held), 2)
                    for w, act, price, end in events:
                        self.assertEqual(w, wave)
                        start -= price
                        self.assertEqual(start, end)
                        self.assertGreaterEqual(start, 0)
                    self.assertEqual(start, b.cash)
                return shop.events

            self.assertEqual(play(), play())
        finally:
            ns.OfflineMenu = old
