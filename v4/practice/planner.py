"""Enumerate affordable SMG baskets and estimate firing damage."""

import math

BASE_DAMAGE = (0, 3, 4, 5, 8)
RANGED_SCALE = (0, 0.5, 0.6, 0.7, 0.8)


def rate(wave, paid, discount=0, free=0):
    if free:
        return 0
    base = 3 * wave // 4 + (paid + 1) * max(1, 2 * wave // 5)
    return math.ceil(base * (100 - min(90, max(0, discount))) / 100)


def dps(guns, stats):
    attack_speed, ranged, percent, crit = stats
    speed = 1 + attack_speed / 100 if attack_speed >= 0 else 1 / (1 - attack_speed / 100)
    multiplier = speed * (1 + min(100, max(0, crit + 1)) * 0.005)
    total = 0.0
    for tier in guns:
        damage = (BASE_DAMAGE[tier] + RANGED_SCALE[tier] * ranged) * (1 + percent / 100)
        total += max(1, damage) / (0.15 if tier == 4 else 0.17)
    return total * multiplier


def plans(weapons, stats, budget, offers):
    """Yield final loadout, damage stats, remaining cash and purchase order."""
    yield weapons, stats, budget, ()
    for index, offer in enumerate(offers):
        name, cost, *effects = offer
        if budget < cost:
            continue
        guns = list(weapons)
        if name.startswith("weapon_smg_"):
            tier = int(name[-1])
            if len(guns) < 6:
                guns.append(tier)
            elif tier in guns and tier < 4:
                guns[guns.index(tier)] += 1
            else:
                continue
        after = tuple(x + y for x, y in zip(stats, effects))
        remaining = offers[:index] + offers[index + 1 :]
        for loadout, buffs, cash, names in plans(
            tuple(sorted(guns)), after, budget - cost, remaining
        ):
            yield loadout, buffs, cash, (name,) + names
