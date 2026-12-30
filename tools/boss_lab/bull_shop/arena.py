"""Private Bull arena using recorded offer distributions and the live Bull policy."""

import json, os
from collections import Counter
from copy import copy
from native_shop import HERE, Shop, metrics


def install(sim, ev):
    standard = sim.opening
    difficulty = int(os.environ.get("BULL_SHOP_DANGER", 5))
    pool = json.loads((HERE / "pool.json").read_bytes())
    generated = {}
    visits = {}

    class Bull(sim.Loadout):
        def __init__(self):
            super().__init__(
                weapons=[], stats=Counter(max_hp=30, armor=10, hp_regeneration=15)
            )
            self.store = Shop(pool, difficulty)

    def opening(b, w, **kw):
        temp = copy(b)
        temp.weapons = [1]
        row, options = standard(temp, w, **kw)
        row[sim.GUNS : sim.GUNS + 25] = 0
        row[193] = 0
        row[7] = max(140, 450 + 4.5 * b.stats["speed"])
        stats = metrics(b)
        row[11] = stats["blast"]
        row[22] = stats["radius"]
        return row, options

    def factory(b, w, seed, scale):
        if scale != 1:
            raise ValueError("Real price model requires scale 1")

        def visit(levels, crates):
            start = len(b.store.events)
            wallet = b.cash
            actions = b.store.visit(b, w, seed, levels, crates)
            generated[seed, w + 1] = metrics(b)
            changes = b.store.events[start:]
            assert wallet - sum(row[2] for row in changes) == b.cash and b.cash >= 0
            visits[seed, w] = dict(
                shop_cash_in=wallet,
                shop_cash_out=b.cash,
                shop_transactions=json.dumps(changes, separators=(",", ":")),
                partial_effects=" ".join(sorted(b.store.unsupported)),
            )
            return actions

        return visit

    def test(variant, first, n=128, save=None, counts=None):
        generated.clear()
        visits.clear()
        sim.lib.use_stance(0)
        sim.shop = factory
        rows = sim.campaign("large", first, n, 1.0, save, counts, Bull)
        for r in rows:
            if r["guns"] or r["income"]:
                raise ValueError("Unexpected loadout")
            r.update(
                dict(blast=30, radius=220, regen=15)
                if r["wave"] == 1
                else generated[r["seed"], r["wave"]]
            )
            r.update(shop_model="bull_recorded_offers_v1", shop_difficulty=difficulty)
            r.update(
                visits.get(
                    (r["seed"], r["wave"]),
                    dict(
                        shop_cash_in="",
                        shop_cash_out="",
                        shop_transactions="[]",
                        partial_effects="",
                    ),
                )
            )
        return rows

    sim.opening = opening
    ev.test = test
