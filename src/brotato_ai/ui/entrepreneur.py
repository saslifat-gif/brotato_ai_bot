"""Double Barrel Shotgun build for the Entrepreneur's expiring balance."""
from __future__ import annotations

from brotato_ai.ui.smg_survival import Build, stat_changes


class ShotgunBuild(Build):
    @staticmethod
    def weapon_tier(name):
        if name in {f"weapon_double_barrel_shotgun_{i}" for i in range(1, 5)}:
            return int(name[-1])
        return 0

    def score(self, choice):
        value = super().score(choice)
        if value < -500 or choice.get("id", "").startswith("weapon_"):
            return value
        d = stat_changes(choice)
        # The character gains extra harvesting and half the usual bonus
        # to % damage. Shotgun pellets already have penetration.
        future = min(1., max(0., (16 - self.wave)/10))
        value += d["harvesting"] * (2.55 if self.stats["harvesting"] < 85 else 1.25) * future
        value -= .62 * max(0, d["percent_damage"])
        value += .46 * d["attack_speed"] + .22 * d["crit_chance"]
        value += .13 * d["range"] if self.stats["range"] < 70 else 0
        if d["piercing"] > 0 and not self.stats["piercing"]:
            value -= 37.
        name = choice.get("id", "")
        if name in {"item_piggy_bank", "item_padding"}:
            return -1000
        if name == "item_vigilante_ring":
            value -= 1.1 * (19-self.wave)
        if name == "item_ricochet":
            value += 9
        return value

    def buy_priority(self, choice, cash):
        value = self.score(choice)
        price = choice.get("price", -1)
        if value <= 0 or price < 0:
            return 0.
        if self.weapon_tier(choice.get("id", "")):
            return value + 25
        # Spend inside this shop. An unaffordable strong offer is worth
        # locking, but holding its purchase price into combat yields zero.
        if self.wave <= 5 and len(self.guns) < 6:
            if (value < 14 and cash >= 16 + 2*self.wave
                    and cash-price < 16 + 2*self.wave):
                return 0.
        if self.wave < 19 and price > .64 * cash and cash >= 35 + 4*self.wave and value < 9:
            return 0.
        return value / (1 + price / (48 + 6*self.wave))
