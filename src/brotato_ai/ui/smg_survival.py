"""Score actual shop/level choices for a six-SMG run in the Crash Zone.

Scores are marginal preferences, not game damage numbers. An additional point
above a soft target is worth less, and losing a point below it costs more.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil


STATS = ("ranged_damage", "percent_damage", "attack_speed", "crit_chance", "range",
         "max_hp", "armor", "hp_regeneration", "lifesteal", "dodge", "speed",
         "luck", "harvesting", "melee_damage")
SPECIAL = ("piercing", "piercing_damage", "bounce", "pickup_range",
           "instant_gold_attracting", "reroll_price_reduction")


def stat_changes(choice):
    result = Counter()
    for effect in choice.get("effects", ()):
        name = effect.get("key", "")
        value = effect.get("value", 0)
        if (not effect.get("custom_key") and not effect.get("stat_scaled")
                and isinstance(value, (float, int))):
            if name.startswith("stat_") or name in SPECIAL:
                result[name.removeprefix("stat_")] += value
    return result


def crown_gain(wave, harvesting):
    """Projected extra income before the last shop with no further upgrades."""
    base = boosted = max(0, int(harvesting))
    gain = 0
    for _ in range(wave + 1, 20):
        gain += boosted - base
        base += (base * 5 + 99) // 100
        boosted += (boosted * 13 + 99) // 100
    return gain


def reroll_fee(wave, paid, free=0, reduction=0):
    if free > 0:
        return 0
    base = 3 * wave // 4 + (paid + 1) * max(1, 2 * wave // 5)
    return ceil(base * (100 - min(90, max(0, reduction))) / 100)


def smg_tier(name):
    return int(name[-1]) if name in {f"weapon_smg_{i}" for i in range(1, 5)} else 0


# These hurt a fast automatic ranged build, add severe one-wave risks or
# introduce effects the base stat deltas cannot represent.
AVOID = frozenset("""
    shackles ball_and_chain weird_ghost hourglass broken_hourglass blood_donation
    blood_bag sad_tomato peacock candy_bag bait alien_baby statue focus
    ghost_outfit decomposing_flesh mouse jellyshield celery_tea
    estys_couch torture blood_laser glass_bow
""".split())


@dataclass
class Build:
    wave: int
    guns: tuple[int, ...]
    stats: Counter
    items: Counter
    hp: float
    weapon_tier = staticmethod(smg_tier)

    def score(self, choice, *, one_hit=False, cannot_heal=False):
        name = choice.get("id", "")
        w = self.wave
        if name.startswith("weapon_"):
            tier = self.weapon_tier(name)
            if not tier:
                return -1000
            if len(self.guns) < 6:
                return 85 + tier * 8
            if tier not in self.guns or tier == 4:
                return -1000
            # Six slots. The shop only auto-merges into the same tier.
            return (0, 10, 16, 26)[tier] + (3 if w < 10 else 0)
        item = name.removeprefix("item_")
        if item in AVOID:
            return -1000
        d = stat_changes(choice)
        a = self.stats
        # A late HP cap can be worth accepting for +8 on every SMG.
        # Preserve growth and armor until the build can absorb boss hits.
        if not one_hit and item == "handcuffs" and (
                w < 16 or self.hp < 58 or a["armor"] < 7 or a["lifesteal"] < 5):
            return -1000
        if not one_hit and item == "glass_cannon" and (w < 11 or a["armor"] + d["armor"] < 6):
            return -1000
        if ((d["max_hp"] < 0 and self.hp + d["max_hp"] < 10)
                or (d["speed"] < 0 and a["speed"] + d["speed"] < 2)):
            return -1000
        if any(e.get("key") in ("lose_hp_per_second", "minimum_weapon_cooldowns",
                                "hp_start_next_wave", "extra_elite_next_wave_chance")
               for e in choice.get("effects", ())):
            return -1000

        def points(key, target, first, later, current=None):
            cur = a[key] if current is None else current
            better = min(target, cur + d[key]) - min(target, cur)
            return better * first + (d[key] - better) * later

        # Flat damage applies to every shot. Let the value decline as the
        # build accumulates flat damage, retaining the benefit of rounding up.
        ranged = max(6.2, min(15, 153 / max(1, 9 + a["ranged_damage"])))
        power = ranged * d["ranged_damage"]
        power += points("percent_damage", 50, 1.22, .74)
        power += points("percent_damage", 8, .52, 0.)
        power += points("attack_speed", 40, 1.24, .69)
        power += points("crit_chance", 85, .46, .1)
        power += points("range", 50, .075, .025)
        # Scale survivability up before dense waves and the first elite.
        defense = points("max_hp", min(78, 17 + 3.05*w), 2.05, .92, self.hp)
        defense += points("armor", min(13, 1+w*.62), 6.1, 2.7)
        defense += points("lifesteal", 7, 4.9, 1.3)
        defense += points("hp_regeneration", 5, 1.15, .65)
        defense += points("dodge", 60, 1.05, 0)
        mobility = points("speed", 20, 2.36, .48)
        mobility += points("speed", 9, .78, 0)
        if a["speed"] >= 29 and d["speed"] > 0:
            mobility = 0
        future = min(1, (20-w)/10)
        economy = points("harvesting", 45, 1.18, .82) * future**1.6
        economy += points("luck", 30, .53, .20) * future
        economy += points("pickup_range", 35, .32, .09) * future
        economy += points("instant_gold_attracting", 100, .55, 0) * future
        # The first additional enemy hit opens a lane and feeds life steal.
        crowd = points("piercing", 1, 49, 9) + points("bounce", 1, 55, 19)
        if w == 19 and a["piercing"] > 0 and d["bounce"] > 0:
            # Ricochet costs 25% damage on the primary target. The last
            # wave rewards direct boss damage if we can already hit a pack.
            crowd -= 48
        if a["piercing"] and d["piercing_damage"] > 0:
            crowd += d["piercing_damage"] * .46
        bonus = {
            "sharp_bullet": 8, "bandana": 4, "ricochet": 10,
            "ugly_tooth": 18, "snail": 19, "tardigrade": 24,
            "community_support": 30, "giant_belt": 23 if w >= 10 else 13,
            "silver_bullet": 25, "baby_with_a_beard": min(31, 12+a["ranged_damage"]),
            "vigilante_ring": 2.4 * max(0, 19-w),
            "bean_teacher": 38 * future, "diploma": 38 * future,
            "glass_cannon": 7, "adrenaline": min(16., .5 * a["dodge"]),
            "power_generator": a["speed"], "wisdom": 22,
            "tentacle": 11 if a["crit_chance"] >= 8 else 6,
            "cute_monkey": 11 if a["lifesteal"] >= 6 else 18, "lemonade": 3, "weird_food": 5,
            "padding": 3, "stone_skin": max(0, a["armor"] * 1.5),
            "grinds_magical_leaf": 12 * (19 - w), "anvil": 15 * min(5, 19 - w),
            "hunting_trophy": min(35, 1.45 * (1 + a["crit_chance"])) * future,
            "coupon": (25 if w <= 6 else 18) * future,
            "piggy_bank": 20 * future if w <= 10 else 0,
            "dangerous_bunny": 24 * future, "scar": 17 * future, "bag": 16 * future,
            "tree": 10 * future if w > 2 else 4, "black_belt": 14 * future,
            "metal_detector": 17 * future, "recycling_machine": 6 * future,
            "crown": 26 * future if w <= 8 else 0,
            "lootworm": (32 if not self.items.get("item_lootworm") else 13) * min(1, max(0, 19-w)/6),
            "mosquitor": 32 if not self.items.get("item_mosquitor") else 15,
            "gentle_alien": -4 if w <= 6 else -11, "lumberjack_shirt": 2 * future,
            "blood_leech": 2, "boxing_glove": 2, "small_magazine": 6,
            "triangle_of_power": -3, "alloy": 4, "tyler": 5, "garden": 5,
            "retromations_hoodie": min(45, 1.6 * a["dodge"]),
        }.get(item, 0)
        if item == "ice_cube":
            # It amplifies subsequent damage for three seconds after the
            # first elemental hit. Owning elemental *stats* cannot proc it.
            if self.items.get("item_ice_cube"):
                return -1000
            if any(self.items.get(k) for k in ("item_sausage", "item_blazemander", "item_scared_sausage")):
                bonus = 7.
        if (one_hit or cannot_heal) and item in {
                "adrenaline", "tentacle", "cute_monkey", "lemonade", "weird_food", "garden"}:
            # Keep the item's other stat changes even when its healing is useless.
            bonus = 0.
        if item == "crown":
            # A fixed cutoff after wave 8 missed a profitable offer with
            # 25 harvesting. Discount uncertain returns for the late shops.
            bonus = max(bonus, min(44., .16*crown_gain(w, a["harvesting"])))
        return power + defense * (.53 if w <= 4 else .81 if w <= 7 else 1.12) + mobility + economy + crowd + bonus

    def buy_priority(self, choice, cash):
        """Return a priority adjusted for cost. Zero means save the money."""
        value = self.score(choice)
        price = choice.get("price", -1)
        if value <= 0 or price < 0:
            return 0.
        if self.weapon_tier(choice.get("id", "")):
            return value + 15
        if len(self.guns) < 6 and self.wave <= 6:
            # Preserve the high weapon-offer rate of the first shops. Delay
            # utility purchases while one more gun adds >=20% firepower.
            if value < 17 or (cash-price <= 26 + 3*self.wave and value < 20):
                return 0.
        # Aim to keep buying equivalent stats at roughly the pre-inflation
        # cost of one Lens. In shop 19 leftover materials have no future use.
        threshold = (0 if self.wave == 19 else .11 if self.wave >= 16 else .215)
        equivalent = price / (1 + self.wave*.13)
        if value < max(.5, threshold*equivalent):
            return 0.
        return value / (1 + equivalent / 44)
