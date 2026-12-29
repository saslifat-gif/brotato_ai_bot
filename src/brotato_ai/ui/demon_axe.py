"""Demon buys equipment with HP. Materials fund rerolls and future max HP."""
from __future__ import annotations

from brotato_ai.ui.smg_survival import AVOID, Build, stat_changes


def axe_tier(name):
    return int(name[-1]) if name in {f"weapon_ghost_axe_{i}" for i in range(1, 5)} else 0


class DemonBuild(Build):
    weapon_tier = staticmethod(axe_tier)

    @property
    def reserve(self):
        """A floor after purchases, allowing an aggressive early weapon search."""
        w = self.wave
        if w <= 3:
            return 3 if len(self.guns) < 6 else 5
        if w <= 6:
            return 6 + 2*(w-4)
        return min(74, 14 + 5*(w-7))

    def score(self, choice):
        name, w, a = choice.get("id", ""), self.wave, self.stats
        if name.startswith("weapon_"):
            t = axe_tier(name)
            if not t:
                return -1000
            if len(self.guns) < 6:
                return 94 + 8*t
            if t not in self.guns or t == 4:
                return -1000
            return (0, 17, 25, 39)[t] + max(0, 12-w)
        item = name.removeprefix("item_")
        if item in AVOID or item in {"handcuffs", "ricochet", "baby_with_a_beard"}:
            return -1000
        d = stat_changes(choice)
        if ((d["speed"] < 0 and a["speed"] + d["speed"] < 2)
                or (d["max_hp"] < 0 and self.hp + d["max_hp"] < self.reserve)
                or (d["range"] < 0 and a["range"] + d["range"] < -15)
                or (d["armor"] < 0 and a["armor"] + d["armor"] < 1)):
            return -1000
        if any(e.get("key") in ("lose_hp_per_second", "minimum_weapon_cooldowns",
                                "hp_start_next_wave", "extra_elite_next_wave_chance")
               for e in choice.get("effects", ())):
            return -1000

        def points(key, goal, before, after):
            delta = min(goal, a[key] + d[key]) - min(goal, a[key])
            return delta * before + (d[key] - delta) * after

        future = min(1., (19-w)/9)
        # Shorter intervals and a wider arc keep the axes hitting as the
        # pack moves past the player. Kills also feed permanent % damage.
        power = points("attack_speed", 60, 1.72, .94)
        power += points("range", 112, .39, .13)
        power += points("melee_damage", 22, 3.45, 2.18)
        power += points("percent_damage", 45, 1.04, .52)
        power += points("crit_chance", 85, .95, .09)
        speed = points("speed", 19, 2.16, .27) + points("speed", 8, 1.13, 0)
        defense = points("armor", 10, 6.8, 3.4) + points("dodge", 60, 1.65, 0)
        defense += points("hp_regeneration", 8, 2.2, .62) + points("lifesteal", 10, 2.37, .92)
        economy = points("harvesting", 65, 1.85, 1.16) * future**1.4
        economy += points("luck", 35, .65, .27) * future
        economy += points("pickup_range", 45, .45, .1) * future
        economy += points("instant_gold_attracting", 100, .61, .05) * future
        bonus = {
            "snail": 15, "ugly_tooth": 12, "tardigrade": 28, "community_support": 44,
            "anvil": 16 * min(5, 19-w), "giant_belt": 34, "silver_bullet": 23,
            "vigilante_ring": 1.8 * (19-w), "adrenaline": min(26., .7*a["dodge"]),
            "retromations_hoodie": min(75, 2.*a["dodge"]), "power_generator": a["speed"],
            "grinds_magical_leaf": 12 * (19-w), "tentacle": 16 if a["crit_chance"] > 6 else 8,
            "cute_monkey": 24, "lemonade": 6, "weird_food": 6, "garden": 11,
            "coupon": 27*future, "piggy_bank": 10*future, "dangerous_bunny": 20*future,
            "scar": 19*future, "bag": 20*future, "tree": 10*future, "black_belt": 17*future,
            "metal_detector": 20*future, "crown": 27*future if w <= 8 else 0,
            "lootworm": 30 * min(1., max(0, 19-w)/6), "mosquitor": 28,
            "hunting_trophy": min(40, 1.55*a["crit_chance"])*future, "lumberjack_shirt": 4*future,
            "wisdom": 16, "ice_cube": 9, "gentle_alien": 6 if w < 12 else -8,
        }.get(item, 0)
        hp_value = 3.1 if self.hp < self.reserve + 10 else 2.2
        return (power + speed + defense * (.55 if w < 5 else .85 if w < 9 else 1.)
                + economy + bonus + hp_value * d["max_hp"])

    def buy_priority(self, choice, cash):
        """The native price is in HP, while a reroll still costs materials."""
        value = self.score(choice)
        price = choice.get("price", -1)
        if value <= 0 or price < 0 or price >= self.hp:
            return 0.
        gain = stat_changes(choice)["max_hp"]
        weapon = axe_tier(choice.get("id", ""))
        net = price - gain
        if net > 0 and self.hp - net < self.reserve:
            return 0.
        if weapon:
            return value + 20
        if self.wave <= 4 and len(self.guns) < 6 and net > 0 and value < 11:
            return 0.
        # HP-positive purchases can finance another axe in the same shop.
        if net < 0:
            return value + 40
        minimum = 2.45 if self.hp > self.reserve + 15 else 3.45
        if value < max(1., minimum * price):
            return 0.
        return value / (1 + .18 * price)

    def allow_roll(self, cash, fee, paid):
        if not fee:
            return True
        if self.wave == 19:
            return cash >= fee and self.hp > self.reserve
        if len(self.guns) < 6 and self.hp >= self.reserve + 1:
            return cash >= fee and paid < (8 if self.wave <= 5 else 6)
        if self.hp <= self.reserve + 2:
            return cash >= fee + 26 and paid < 2
        keep = min(170, 8*self.wave)
        return cash >= fee + keep and paid < 5


class NightmareDemonBuild(DemonBuild):
    """Give the six axes time to scale without spending the next hit's HP."""

    @property
    def reserve(self):
        # The first Nightmare loss came from a single charger hit at
        # 12/12 HP in wave seven. Keep 20 HP after shop six, then let
        # the standard late-game floor catch up.
        floor = super().reserve
        if self.wave <= 3 and len(self.guns) < 6:
            return floor
        return max(floor, 4 * (self.wave - 1))

    def score(self, choice):
        value = super().score(choice)
        if value < -500 or choice.get("id", "").startswith("weapon_"):
            return value
        changes = stat_changes(choice)
        if self.hp < self.reserve + 7:
            value += 2 * changes["max_hp"]
        if self.stats["armor"] < 3 and self.wave <= 9:
            value += 2 * changes["armor"]
        return value
