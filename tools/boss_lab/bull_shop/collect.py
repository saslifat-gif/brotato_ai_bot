"""Generate independent Bull shop trajectories from the Builder's fixed offer pool."""

import random, sys, json, gzip, contextlib, os
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import native_shop as ns

HERE = Path(__file__).resolve().parent
POOL = json.loads((HERE / "pool.json").read_bytes())
STATS = "max_hp armor hp_regeneration speed dodge melee_damage ranged_damage elemental_damage percent_damage explosion_damage explosion_size harvesting luck items_price recycling_gains free_rerolls reroll_price_reduction lifesteal attack_speed crit_chance range engineering".split()
ROLES = "buy lock reroll next_wave upgrade_choice take_item recycle_item".split()


def frame(menu, w, phase, cash, build, actions, stats):
    items = Counter(c["id"] for c in build["items"])
    if menu.last_wave != w:
        menu.last_wave = w
        menu.steps = menu.uproll = menu.ushop = 0
        menu.flips = set()
    fee = (
        ns.reroll_fee(w, menu.paid, menu.free, stats["reroll_price_reduction"])
        if phase == "shop"
        else ns.reroll_fee(w, menu.uproll)
    )
    lookup = {a["cell"]: a["choice"] for a in actions if a["role"] == "buy"}
    cards = []
    held = sum(c.get("locked", False) for c in lookup.values())
    for a in actions:
        role = a["role"]
        c = a.get("choice") or (lookup[a["cell"]] if role == "lock" else {})
        name = c.get("id", "")
        cost = (
            fee
            if role == "reroll"
            else c["price"]
            if role in ("buy", "lock")
            else -ns.recycle(c, w, stats)
            if role == "recycle_item"
            else 0
        )
        cards.append(
            [
                role,
                name,
                int(a["enabled"]),
                cost,
                int(c.get("locked", False)),
                items[name],
                w - c.get("offer_wave", w),
                int(name in menu.flips),
            ]
        )
    return [
        w,
        phase,
        cash,
        menu.paid if phase == "shop" else menu.uproll,
        menu.free if phase == "shop" else 0,
        held,
        items["item_power_generator"],
        [stats[s] for s in STATS],
        cards,
    ]


def track(menu, phase, action, row, index):
    role = action["role"]
    if role == "reroll":
        if phase == "upgrade":
            menu.uproll += 1
        else:
            menu.ushop += 1
    if role == "lock":
        menu.flips.add(row[-1][index][1])
    if phase == "shop":
        menu.steps += 1


class Teacher(ns.OfflineMenu):
    last_wave = None

    def decide(self, *args):
        row = frame(self, *args)
        a = super().decide(*args)
        idx = next(i for i, u in enumerate(args[4]) if u["id"] == a["id"])
        track(self, args[1], a, row, idx)
        self.buffer.append([row, idx])
        return a


def example(seed):
    rng = random.Random(seed)
    b = SimpleNamespace(
        items=Counter(), stats=Counter(max_hp=30, hp_regeneration=15, armor=10), cash=30
    )
    shop = ns.Shop(POOL, 5)
    shop.menu = Teacher(5)
    shop.menu.buffer = []
    income = [
        20,
        42,
        67,
        88,
        125,
        147,
        177,
        141,
        385,
        358,
        223,
        333,
        335,
        310,
        398,
        383,
        259,
        360,
        370,
    ]
    for w, earn in enumerate(income, 1):
        b.cash += max(1, round(earn * rng.uniform(0.5, 1.45) + b.stats["harvesting"]))
        b.stats["harvesting"] += (max(0, b.stats["harvesting"]) + 19) // 20
        levels = 1 + int(rng.random() < (0.52 if 3 <= w <= 10 else 0.16))
        shop.visit(b, w, seed, levels, int(rng.random() < 0.20))
    return shop.menu.buffer


if __name__ == "__main__":
    start, n = map(int, sys.argv[1:3])
    count = 0
    with (
        gzip.open(HERE / f"data{start}.jsonl.gz", "xt", compresslevel=1) as out,
        open(os.devnull, "w") as quiet,
    ):
        for i in range(n):
            with contextlib.redirect_stdout(quiet):
                buf = example(start + i)
            count += len(buf)
            out.write(json.dumps([start + i, buf], separators=(",", ":")) + "\n")
            if (i + 1) % 32 == 0:
                print(i + 1, count, flush=True)
    print("done", count, flush=True)
