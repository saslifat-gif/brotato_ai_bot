"""Bull explosion arithmetic for the HUD and the native shop."""
from __future__ import annotations

from collections import Counter
from math import ceil, floor


def blast_estimate(stats):
    """Noncritical base and three 300% coefficients before game rounding."""
    base = 30 + 3*sum(stats.get(k, 0) for k in ("melee_damage", "ranged_damage", "elemental_damage"))
    bonus = stats.get("percent_damage", 0) + stats.get("explosion_damage", 0)
    return max(0., base * max(0., 1. + bonus/100.))


def explosion_points(effects):
    return sum(e.get("value", 0) for e in effects if e.get("key") == "explosion_damage"
               and not e.get("custom_key") and not e.get("stat_scaled")
               and isinstance(e.get("value"), (int, float)))


def shop_hit(stats, generators=0):
    """Native menu stats already contain Power Generator's flat penalty."""
    s = Counter(stats)
    s["percent_damage"] += generators * max(0, int(s["speed"]))
    return max(1, floor(blast_estimate(s)+.5+1e-9))


def pressure_cost(hit, health=350):
    """Smoothed blasts above the three-hit Pursuer target.

    Retain half of the integer steps and half of the continuous ratio.
    This rewards intermediate progress towards the next breakpoint.
    """
    raw = max(3., health/max(1, hit))
    return .5*(raw+ceil(raw))


def seek_upgrade(build, score, delta, cash, fee):
    """Compare the first refresh to keeping an ordinary level-up.

    The median best upgrade in 199 earlier refreshes near the wave 11
    Bull screen was 22.8. Price the fee at 0.35 score per material
    (near the median of the previous Bull shop purchases). Leave the
    shop 8 materials per wave and preserve valuable breakpoints.
    """
    w, stats = build.wave, build.stats
    if (build.character != "character_bull" or build.weapons or not 9 <= w <= 16
            or stats.get("speed", 0) >= 34 or cash - fee < 8*w or fee < 0
            or score + .35*fee >= 22.):
        return False
    if (delta.get("speed", 0) > 0 or delta.get("dodge", 0) >= 6
            or delta.get("armor", 0) >= 2 or delta.get("max_hp", 0) >= 6
            or delta.get("hp_regeneration", 0) > 0 and stats.get("hp_regeneration", 0) < 50):
        return False
    # An ordinary level-up changes stats but cannot add a generator.
    generators = build.items.get("item_power_generator", 0)
    before = shop_hit(stats, generators)
    after = Counter(stats)
    after.update(delta)
    threshold = 350 if w < 11 else 552
    return not 3*before < threshold <= 3*shop_hit(after, generators)


def pursuit_margin_hp(build, delta, effects=()):
    """Value the late escape margin against a group of Pursuers.

    Treat the remaining gap to contact as uniform over one combined
    player + pursuer radius (21 + 26). A player speed point buys 4.5
    units/s. A point off enemy speed buys 6 against a 600 unit/s chase.
    Use three approaches in a group, capped at one saved contact.
    """
    if build.character != "character_bull" or build.weapons or not 8 <= build.wave <= 19:
        return 0.
    speed = build.stats.get("speed", 0)
    enemy = sum(e["value"] for e in effects if e.get("key") == "enemy_speed"
                and not e.get("stat_scaled") and not e.get("custom_key")
                and isinstance(e.get("value"), (int, float)))
    gain = min(180., 4.5*(speed + delta.get("speed", 0)) - 6.*enemy) - min(180., 4.5*speed)
    distance = gain * (18 / 60)
    armor = build.stats.get("armor", 0)
    price = (18 if build.wave < 11 else 28) * (1 - armor/(15 + abs(armor)))
    # Four wave-17 runs averaged 4.4 to 7.2 Pursuers within 350.
    # Reduce the weight before the first Pursuer wave.
    approaches = min(3, build.wave - 7)
    return price * max(-1., min(1., approaches * distance / 47.))


def saved_hp(build, choice, delta):
    """Approximate marginal HP saved against one fresh Pursuer.

    This is a limited bonus for avoiding another contact, separate from
    ordinary damage. A blast may be triggered by something else or hit
    several enemies. No credit for damage beyond the three-blast target.
    Shrink the estimate earlier in the run when future gear is unknown.
    """
    w = build.wave
    if build.weapons or build.character != "character_bull":
        return 0.
    # Use ordinary (unbuffed) HP and contact damage observed on this
    # profile. Do not price several enemies for a single shared blast.
    if 4 <= w <= 10:
        health, contact, weight = 350, 18, (w-3)/7
    elif 12 <= w <= 16:
        health, contact, weight = 552, 28, (w-11)/5
    elif 17 <= w <= 18:
        health, contact, weight = 619, 32, (w-16)/2
    else:
        return 0.
    stats = build.stats
    generators = build.items.get("item_power_generator", 0)
    before = shop_hit(stats, generators)
    final = Counter(stats)
    final.update(delta)
    final["explosion_damage"] += explosion_points(choice.get("effects", ()))
    after = shop_hit(final, generators + int(choice.get("id") == "item_power_generator"))
    difference = pressure_cost(before, health)-pressure_cost(after, health)
    armor = stats.get("armor", 0)
    price = contact*(1-armor/(15+abs(armor)))
    weight *= min(1., max(0., stats.get("hp_regeneration", 0)/30.))
    return weight * price * max(-1.25, min(1.25, difference))
