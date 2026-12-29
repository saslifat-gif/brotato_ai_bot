"""Glass-cannon priorities for direct attackers. Keep the guide's weapons."""
from __future__ import annotations

from collections import Counter
from math import ceil, log

from brotato_ai.domain.offense import ATTACK_BUILDS
from brotato_ai.ui.loadout_math import evaluate, harvest_return, stat_gain
from brotato_ai.ui.roster import KING_ITEM_HP, family
from brotato_ai.ui.smg_survival import AVOID, stat_changes

DAMAGE = frozenset(("percent_damage", "ranged_damage", "melee_damage", "elemental_damage",
                    "crit_chance", "attack_speed", "engineering"))
DEFENSE = frozenset(("armor", "hp_regeneration", "lifesteal", "max_hp", "dodge"))
BLAST = frozenset(("character_artificer", "character_vagabond"))
SPECIAL_DAMAGE = frozenset(("bandana", "sharp_bullet", "pumpkin", "giant_belt", "ricochet",
                            "silver_bullet", "community_support", "vigilante_ring", "baby_with_a_beard",
                            "glass_cannon", "triangle_of_power"))


def attack_gain(build, change, numbers):
    """Log ratio of damage for the same kit on either side of a stat offer.

    Soldier's native shop totals already include the two standing bonuses.
    Artificer's explosion bonus is separate from the direct hit.
    """
    char, gear = build.character, build.weapons
    if not gear or not numbers:
        return None
    start = Counter(build.stats)
    end = start.copy()
    end.update(stat_gain(char, change))
    try:
        before = evaluate(char, gear, gear, start, numbers).dps
        after = evaluate(char, gear, gear, end, numbers).dps
    except (KeyError, IndexError, TypeError, ZeroDivisionError, ValueError):
        return None
    if min(before, after) <= 0:
        return None
    return 100*log(after/before)


def attack_priority(build, choice, prior, cash, numbers, guide):
    """Spend on output and mobility, preserving one ordinary hit where possible."""
    char, name = build.character, choice.get("id", "")
    if char not in ATTACK_BUILDS or not guide or family(name) or not build.weapons:
        return prior
    item = name.removeprefix("item_")
    if item in guide.avoid.split() or item in AVOID and prior <= 0:
        return prior
    a, w = build.stats, build.wave
    d = stat_changes(choice)
    if char == "character_hunter" and item == "handcuffs":
        # A permanent cap freezes fractional shop HP at its integer value.
        # Six Crossbows grant Medieval armor, already in the live total.
        # Keep one ordinary wave-19 Pursuer contact (32 raw damage), with
        # no credit for future purchases, dodge or a temporary shield.
        armor = a["armor"]
        if int(build.hp) <= ceil(32 * (1 - armor / (15 + abs(armor)))):
            return 0. if cash is not None else -1000.
    if any(e.get("key") in ("lose_hp_per_second", "minimum_weapon_cooldowns",
                            "hp_start_next_wave", "extra_elite_next_wave_chance")
           for e in choice.get("effects", ())):
        return prior
    if char == "character_king" and name.startswith("item_") and not build.items[name]:
        d["max_hp"] += KING_ITEM_HP.get(choice.get("tier"), 0)
    after = stat_gain(char, d)
    if cash is not None and d["harvesting"] > 0 and all(
            (e.get("key") == "stat_harvesting" or (e.get("value") or 0) <= 0)
            and not e.get("custom_key") for e in choice.get("effects", ())
            if isinstance(e.get("value"), (float, int))):
        # A 71-material White Flag in Soldier's wave-7 shop returned only
        # 70 through the last shop, even before giving up enemy drops.
        returns = harvest_return(w, a["harvesting"], after["harvesting"],
                                 bool(build.items.get("item_crown")))
        if (returns <= (choice.get("price") or 0)
                or any(e.get("key") == "number_of_enemies" and e.get("value", 0) < 0
                       for e in choice.get("effects", ()))):
            return 0.
    hp = build.hp + after["max_hp"]
    if ((hp < 10 and after["max_hp"] < 0) or (d["speed"] < 0 and a["speed"] + d["speed"] < 2)):
        return 0. if cash is not None else -1000.
    raw = (w+4) * (1.35 if char == "character_jack" else 1.)
    armor = a["armor"] + after["armor"]
    fragile = hp <= raw * (1. - armor/(15+abs(armor))) + 1
    exposed = build.hp <= raw * (1. - a["armor"]/(15+abs(a["armor"]))) + 1
    if fragile and (after["max_hp"] < 0 or after["armor"] < 0):
        return 0. if cash is not None else -1000.
    attack = any(d[k] for k in DAMAGE) or (d["range"] and char == "character_hunter")
    procs = item in SPECIAL_DAMAGE or (char in BLAST and item in (
        "dynamite", "plastic_explosive", "explosive_shells", "greek_fire", "snake", "scared_sausage"))
    # Do not restore a rejected exotic effect just because it also adds
    # damage. The Glass Cannon item is an explicit exception to the older
    # armor floor. A pure offensive trade can pass with a defensive cost.
    trade = attack and (d["armor"] < 0 or d["max_hp"] < 0 or d["dodge"] < 0)
    # Jack starts at -70% enemies. One early Gentle Alien can add targets
    # for the six Icicles and directly improves both damage and max HP.
    income = (item == "gentle_alien" and char == "character_jack" and w <= 9
              and len(build.weapons) == 6 and a["attack_speed"] >= 15 and not build.items[name]
              and d["percent_damage"] > 0 and d["max_hp"] > 0)
    if prior <= 0 and not (income or item == "glass_cannon" or trade and all(
            e.get("key", "").startswith("stat_") for e in choice.get("effects", ()))):
        return prior
    price = max(0., choice.get("price") or 0.)
    scale = 1. if cash is None else 1. + price/(43*(1+.13*w))
    gear = {family(n) for n in build.weapons}
    gain = attack_gain(build, d, numbers) if attack else None
    if (char == "character_hunter" and gear == {"crossbow"} and gain is not None
            and gain <= .001 and len(build.weapons) == 6):
        # Lens trades +1 ranged for -5 range. These cancel on a bow,
        # and losing a range breakpoint can lower the damage multiplier.
        # Insanity also has no upside once every bow always crits.
        capped = all(numbers[n]["crit_chance"] + a["crit_chance"]/100 >= 1.
                     for n in build.weapons)
        # A first Tentacle still supplies healing. Decline another on
        # an HP-capped one-hit setup only when no crit chance is gained.
        duplicate = (item == "tentacle" and capped and build.items.get(name)
                     and build.at_hp_cap() and exposed)
        if item == "lens" or (item == "insanity" and capped) or duplicate:
            return 0. if cash is not None else -10.
    # A -3% damage line on Metal Plate is a cost. Likewise +3 melee
    # damage on a set of Icicles doesn't turn an HP buy into an attack buy.
    improves = (gain > .001 if gain is not None else
                any(d[k] > 0 for k in DAMAGE) or (char == "character_hunter" and d["range"] > 0))
    if char in BLAST and d["elemental_damage"] > 0:
        improves = True
    if any(d[k] > 0 for k in DEFENSE) and not (improves or procs or d["speed"] > 0 or d["range"] > 0
            or w <= 9 and d["harvesting"] > 0 or d["piercing"] > 0 or d["bounce"] > 0):
        if exposed and (d["max_hp"] > 0 or d["armor"] > 0):
            return .55*prior
        if item != "tardigrade":
            return 0. if cash is not None else .07*prior
    if (d["crit_chance"] > 0 and gain is not None and not improves and not procs
            and all(e.get("key") == "stat_crit_chance" for e in choice.get("effects", ()))):
        # Only a wholly wasted crit offer is suppressed. A lower-tier
        # weapon below 100% can still benefit even if another is capped.
        return 0. if cash is not None else -10.
    if w == 19 and cash is not None and item in {"lumberjack_shirt", "tree"}:
        return 0.
    # Ranged pierce increases the number of possible hits per shot. Keep
    # proc scores separate from modeled single-target DPS.
    extra = 0.
    if income:
        extra += 9.
    if d["speed"] > 0 and a["speed"] < 27:
        extra += 2.5*min(d["speed"], 27-a["speed"])
    if char == "character_artificer":
        extra += 6*d["elemental_damage"]
    if procs and not (item == "vigilante_ring" and w >= 16):
        extra += 20
    if item == "glass_cannon" and d["percent_damage"] > 0:
        extra += 26
    if d["range"] > 0 and gear & {"icicle", "crossbow", "sniper_gun", "revolver", "pistol"}:
        extra += .21*d["range"]
    if gain is not None:
        extra += 2.3*max(-35., min(38., gain))
        if gain > 0:
            extra += 10
    elif attack:
        extra += 1.4*d["percent_damage"] + 1.3*d["attack_speed"] + d["crit_chance"]
    if not extra:
        return prior
    # Preserve early copies of the guide weapon above minor stat buys.
    result = max(0., prior) * (.7 if gain is not None else 1.) + extra/scale
    if cash is not None:
        return min(105., max(0., result))
    return result

