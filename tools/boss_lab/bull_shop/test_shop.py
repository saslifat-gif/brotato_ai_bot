"""No game client required."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from native_shop import HERE, Shop, price, stats_of, metrics


class TestShop(unittest.TestCase):
    def test_prices(self):
        self.assertEqual(price(40, 13, -5), 99)
        self.assertEqual(price(40, 13, -10), 94)
        self.assertEqual(price(40, 14, -10), 99)

    def test_damage(self):
        s = stats_of(
            [
                dict(
                    effects=[
                        dict(key="stat_melee_damage", value=3),
                        dict(key="stat_speed", value=10),
                        dict(key="stat_percent_damage", value=-5),
                        dict(
                            key="stat_percent_damage", value=1, stat_scaled="stat_speed"
                        ),
                        dict(
                            key="stat_percent_damage",
                            value=-2,
                            custom_key="temp_stats_on_hit",
                        ),
                        dict(key="explosion_damage", value=15),
                    ]
                )
            ]
        )
        self.assertEqual(
            metrics(SimpleNamespace(stats=s, items=Counter(item_power_generator=1)))[
                "blast"
            ],
            47,
        )

    def test_campaign_boundaries(self):
        p = json.loads((HERE / "pool.json").read_bytes())
        self.assertNotIn("match-020", p["sources"])

        def probe(seed, danger):
            shop = Shop(p, danger)
            b = SimpleNamespace(
                items=Counter(),
                stats=Counter(max_hp=30, hp_regeneration=15, armor=10),
                cash=0,
            )
            for w in range(1, 20):
                b.cash += w * 17
                before = b.cash
                log = shop.visit(b, w, seed, w % 3, int(w % 4 == 0))
                self.assertEqual(log.split()[-1], "next_wave")
                self.assertNotIn("weapon_", log)
                self.assertEqual(
                    before - b.cash, sum(x[2] for x in shop.events if x[0] == w)
                )
                self.assertLessEqual(len(shop.held), 2)
            self.assertTrue(all(r[-1] >= 0 for r in shop.events))
            return shop.events

        with redirect_stdout(StringIO()):
            for danger in (5, 6):
                self.assertEqual(probe(500, danger), probe(500, danger))
                self.assertNotEqual(probe(500, danger), probe(501, danger))


if __name__ == "__main__":
    unittest.main()
