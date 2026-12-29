"""Compare complete equipment sets using the native menu's numeric weapon data.

These are relative estimates for a target in reach. Damage to additional
enemies, the fraction of attacks in range and future kill procs are separate
from direct DPS. Never treat an estimated improvement as permission to click.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import floor, log

from brotato_ai.ui.roster import PROFILES, family
from brotato_ai.ui.build_guides import guide_for
from brotato_ai.ui.smg_survival import SPECIAL, STATS, reroll_fee, stat_changes


def effect_id(name):
    value = 5381
    for char in name:
        value = (33 * value + ord(char)) & 0xffffffff
    return str(value)


BUILD_STATS = STATS + ("engineering", "elemental_damage")
EFFECT_IDS = {name: effect_id("stat_" + name if name in BUILD_STATS else name)
              for name in BUILD_STATS + SPECIAL + ("explosion_damage", "hp_cap", "weapon_slot")}
SCALES = {int(value): name for name, value in EFFECT_IDS.items()}
# Quarterstaff's first scaling source is character level. It has a
# dedicated native identifier distinct from the ordinary combat stats.
SCALES[1845758347] = "level"
DAMAGE_STATS = ("percent_damage", "melee_damage", "ranged_damage", "elemental_damage")
GAIN_FACTORS = {
    "character_bull": dict(hp_regeneration=1.5),
    "character_doctor": dict(armor=.5, hp_regeneration=2.),
    "character_hunter": dict(crit_chance=1.25, harvesting=0., max_hp=.67),
    "character_lich": dict.fromkeys(DAMAGE_STATS, .5),
    "character_golem": dict(max_hp=1.33, armor=1.33),
    "character_vampire": dict(max_hp=.75),
    "character_chunky": dict(max_hp=1.25, hp_regeneration=.5, dodge=.5, speed=0.),
    "character_cyborg": dict(ranged_damage=3., engineering=.25, melee_damage=0., elemental_damage=0.),
    "character_artificer": dict(armor=.5),
    "character_mage": dict(elemental_damage=1.25, ranged_damage=0., melee_damage=0., engineering=.5),
    "character_arms_dealer": dict.fromkeys(DAMAGE_STATS, 1.33),
    "character_technomage": dict(melee_damage=0., ranged_damage=0.),
    "character_vagabond": dict(luck=.5, harvesting=.5),
    "character_knight": dict(attack_speed=.5, harvesting=.2),
}


SCALED_PENALTIES = {
    "character_chunky": ("speed",),
    "character_bull": ("hp_regeneration",),
    "character_doctor": ("hp_regeneration",),
    "character_lich": DAMAGE_STATS,
    "character_cyborg": ("melee_damage", "ranged_damage"),
    "character_knight": ("harvesting",),
    "character_mage": ("elemental_damage", "melee_damage", "ranged_damage"),
}


def stat_gain(character, delta):
    """Prices and offer text are unmodified. Live totals already include modifiers."""
    factors = GAIN_FACTORS.get(character, {})
    # Consecutive native shop readings show these penalties also scale.
    # For example, Cute Monkey costs Cyborg three points, not one.
    return Counter({key: value * factors.get(key, 1.) if value > 0 or key in SCALED_PENALTIES.get(character, ())
                    else value for key, value in delta.items()})


def bonuses(weapons, numbers, character):
    """The table row is the entire bonus at that count, not an increment."""
    counts = Counter(s for name in weapons for s in numbers[name]["sets"])
    total = Counter()
    for group, count in counts.items():
        if character == "character_vagabond":
            count = len(weapons)
        if count > 1:
            levels = numbers[group]
            for key, value in levels[min(len(levels), count - 1) - 1].items():
                total[key.removeprefix("stat_")] += value
    return total


def effective_hp(stats, cap=60):
    """Expected raw damage budget under independent, equal-sized hits."""
    armor = stats["armor"]
    mitigation = armor / (15 + abs(armor))
    dodge = min(cap, max(0, stats["dodge"])) / 100
    return max(1, stats["max_hp"]) / ((1 - mitigation) * (1 - dodge))


def attack_frames(weapon, speed):
    # Frame-based cooldown plus an allowance for swing or firing recovery.
    # Compare the same weapons at both ends of a recovery-time interval too.
    factor = 1 + speed / 100 if speed >= 0 else 1 / (1 - speed / 100)
    frames = max(1., floor(weapon["cooldown"] / factor))
    burst = weapon.get("additional_cooldown_every_x_shots", -1)
    if burst > 0:
        frames *= 1 + (max(1, weapon["additional_cooldown_multiplier"]) - 1) / burst
    return frames


def rounded_hit(scaled_base, damage_percent):
    """Truncate the combined scaling once, then round the modified hit."""
    return max(1, floor(floor(scaled_base + 1e-7) * (1 + damage_percent/100) + .5000001))


def shield_hit(base_with_armor, damage_percent):
    return rounded_hit(base_with_armor, damage_percent)


@dataclass(frozen=True)
class Output:
    dps: float
    health: float
    healing: float
    # Expected stat earned per 100 kills if kill shares match direct DPS.
    growth: Counter
    sets: Counter


def evaluate(character, initial, weapons, live, numbers, *, recovery=1.):
    """Apply only the set difference to the already-bonused live stats."""
    stats = Counter(live)
    before = bonuses(initial, numbers, character)
    sets = bonuses(weapons, numbers, character)
    # Undo the modified *old* bonus before adding the modified new one.
    # E.g. losing Hunter's old HP bonus must undo exactly its reduced gain.
    stats.subtract(stat_gain(character, before))
    stats.update(stat_gain(character, sets))
    if stats.get("hp_cap", 0) > 0:
        # Stat offers already use the effective HP delta. Only a newly
        # lost weapon-set bonus can consume the remaining buffer here.
        lost = max(0., live.get("max_hp", 0) - stats["max_hp"])
        stats["max_hp"] = min(stats["hp_cap"], stats["max_hp"] + min(lost, stats.get("hp_excess", 0)))
    if character == "character_hunter":
        stats["percent_damage"] += int(stats["range"] / 10)
    if character == "character_chunky":
        stats["percent_damage"] += int(stats["max_hp"] / 3)
        # Padding's wallet bonus applies to Chopper scaling but does
        # not count as permanent HP for the character's damage bonus.
        stats["max_hp"] += stats["padding_hp"]
        if stats["hp_cap"] > 0:
            stats["max_hp"] = min(stats["max_hp"], stats["hp_cap"])
    if character == "character_golem":
        stats["percent_damage"] += stats["power_generators"] * max(0, int(stats["speed"]))
        stats["max_hp"] = floor(stats["max_hp"] + 1e-7)
    if character == "character_knight":
        stats["melee_damage"] += 2 * stats["armor"]
    if character == "character_generalist":
        # Shop totals are before the links. Read both from the same raw
        # pair so the conversion cannot feed itself. On w6 the shop's
        # 11/3 resulted in 17 melee and 8 ranged, including the odd point.
        melee, ranged = stats["melee_damage"], stats["ranged_damage"]
        stats["melee_damage"] += 2 * ranged
        stats["ranged_damage"] += int(melee / 2)
    if character == "character_king":
        # Each tier IV replaces a lower tier or fills the merged slot.
        tiers = Counter(int(w[-1]) for w in weapons)
        old = Counter(int(w[-1]) for w in initial)
        bonus = 25 * (tiers[4] - old[4]) - 15 * (tiers[1] - old[1])
        stats["percent_damage"] += bonus
        stats["attack_speed"] += bonus
    cap = {"character_ghost": 90, "character_cryptid": 70}.get(character, 60)
    damage = healing = 0.
    growth = Counter()
    for name in weapons:
        weapon = numbers[name]
        speed = stats["attack_speed"] + weapon.get("attack_speed_mod", 0)
        hit = weapon["damage"]
        for index, scale in weapon["scaling_stats"]:
            hit += stats[SCALES[int(index)]] * scale
        if character == "character_ghost" and "set_ethereal" in weapon["sets"]:
            hit += 10
        if character == "character_brawler" and "set_unarmed" in weapon["sets"]:
            speed += 50
        if character == "character_doctor" and "set_medical" in weapon["sets"]:
            speed += 200
        for fx in weapon.get("effects", ()):
            if fx.get("key") == "EFFECT_WEAPON_STACK" and fx.get("stat_name") == "damage":
                others = sum(w[:-2] == fx["weapon_stacked_id"] for w in weapons) - 1
                hit += max(0, others) * fx["value"]
        # Keep fractional upgrades for weapons without a verified rounding rule.
        modifier = stats["percent_damage"]
        if character == "character_artificer" and "set_explosive" in weapon["sets"]:
            # This bonus is additive, even for Shredder's non-blast hits.
            # Fall back to the character bonus before the first autosave.
            modifier += stats.get("explosion_damage") or 175
        if ((character in ("character_golem", "character_vampire") and family(name) == "spiky_shield")
                or (character == "character_hunter" and family(name) == "crossbow")
                or (character == "character_chunky" and family(name) == "chopper")):
            # Sum all contributions before truncating. On Hunter 075921
            # this matched all 110 wave-opening bow damage readings.
            hit = rounded_hit(hit, modifier)
        else:
            hit = max(1., hit * (1 + modifier / 100))
        crit = min(1., max(0., weapon["crit_chance"] + stats["crit_chance"] / 100))
        hit *= 1 + crit * (weapon["crit_damage"] - 1)
        frames = attack_frames(weapon, speed) + recovery * (2 if weapon["type"] else 12)
        rate = 60 * weapon.get("nb_projectiles", 1) / frames
        healing += rate * min(1., max(0., stats["lifesteal"]/100 + weapon.get("lifesteal", 0)))
        dps = hit * rate
        damage += dps
        for fx in weapon.get("effects", ()):
            if fx.get("key") == "effect_gain_stat_every_killed_enemies" and fx.get("value", 0) > 0:
                growth[fx["stat"].removeprefix("stat_")] += dps * fx["stat_nb"] / fx["value"]
    for key in growth:
        growth[key] *= 100 / damage
    if character == "character_golem":
        healing = 0.
    return Output(damage, effective_hp(stats, cap), min(10., healing), growth, sets)


def after_merge(held, pair):
    if held.count(pair) < 2 or not family(pair) or pair.endswith("_4"):
        return ()
    remaining = list(held)
    remaining.remove(pair)
    remaining.remove(pair)
    return tuple(remaining) + (pair[:-1] + str(int(pair[-1])+1),)


@dataclass(frozen=True)
class Comparison:
    pair: str
    final: tuple[str, ...]
    before: Output
    after: Output
    conservative_gain: float
    price: int
    growth_floor: float | None = None
    control_floor: float | None = None

    def priority(self, wave):
        # Express marginal log output in percentage points. Charge the
        # same inflation-adjusted opportunity cost as normal item shopping.
        cost = self.price / (1 + wave * .13)
        if self.conservative_gain <= (.0 if wave == 19 else .20 * cost):
            return 0.
        return self.conservative_gain / (1 + cost / 43)


def ethereal_floor(build, final, numbers):
    """Least log DPS advantage at a wave opening under matched kill budgets.

    Estimate kill shares from each weapon's direct output, then apply BOTH
    growth rates to the next wave. Hold all later purchases and stack hits
    equal. Kills are scenarios, not an assumption that extra DPS earns more.
    """
    held = build.weapons
    if (build.character != "character_masochist" or not 1 <= build.wave <= 19
            or {family(w) for w in held} != {"ghost_axe", "ghost_flint"}
            or Counter(map(family, held)) != Counter(map(family, final))):
        return None
    worst = float("inf")
    axes = {"attack_speed", "percent_damage"}
    for recovery in (.5, 1., 1.5):
        # Zero growth is the current loadout. The nonzero scenarios cover
        # sparse through horde waves (up to 1160 recorded kills per wave).
        for kills in (0, 150, 300, 600, 1200):
            old, new = Counter(build.stats), Counter(build.stats)
            for _ in range(build.wave + 1, 21):
                a = evaluate(build.character, held, held, old, numbers, recovery=recovery)
                b = evaluate(build.character, held, final, new, numbers, recovery=recovery)
                if set(a.growth) != axes or set(b.growth) != axes:
                    return None
                worst = min(worst, 100 * log(b.dps / a.dps))
                for key in axes:
                    old[key] += kills * a.growth[key] / 100
                    new[key] += kills * b.growth[key] / 100
    return worst


def support_comparison(build, pair, final, price, numbers):
    """Pacifist values control and income. A Taser may replace one Hand late."""
    held = build.weapons
    if len(held) != 6 or any(family(k) != "hand" for k in held):
        return None
    new = family(final[-1])
    if new not in ("hand", "taser") or (new == "taser" and build.wave < 14):
        return None
    if new == "taser" and not any(e["key"] == "effect_slow_in_zone" and e.get("value", 0) > 0
                                  for e in numbers[final[-1]].get("effects", ())):
        return None
    for name in tuple(held) + tuple(final):
        kinds = set(numbers[name]["sets"])
        expected = {"set_support", "set_unarmed" if family(name) == "hand" else "set_elemental"}
        if kinds != expected:
            return None

    def income(names):
        result = 0
        for name in names:
            if family(name) == "hand":
                flat = [e["value"] for e in numbers[name]["effects"] if e["key"] == "stat_harvesting"
                        and not e.get("stat_scaled") and not e.get("custom_key")]
                if len(flat) != 1 or flat[0] <= 0:
                    raise ValueError("unrecognized Hand stat")
                result += flat[0]
        return result

    def rate(names, swing, shot):
        value = 0.
        for key in names:
            weapon = numbers[key]
            frames = attack_frames(weapon, build.stats["attack_speed"])
            if family(key) == "hand":
                value += 60 / (frames + swing)
            else:
                # Assumed useful slow events per projectile, accounting
                # for repeated hits in a pack. No damage or kill credit.
                value += .75 * weapon["nb_projectiles"] * 60 / (frames + shot)
        return value

    char = build.character
    a = evaluate(char, held, held, build.stats, numbers)
    b = evaluate(char, held, final, build.stats, numbers)
    extra = income(final) - income(held) + b.sets["harvesting"] - a.sets["harvesting"]
    if extra < 0:
        return None
    # Compare the rate of control events over the same raw incoming
    # damage budget. Losing three Unarmed dodge points can be decisive.
    margins = [100 * log(rate(final, s, t)*b.health / (rate(held, s, t)*a.health))
               for s, t in ((12, 2), (34, 12))]
    if min(margins) <= 0:
        return None
    returned = harvest_return(build.wave, build.stats["harvesting"], extra, bool(build.items.get("item_crown")))
    gain = min(margins) + .10 * returned / (1 + .13*((build.wave+20) / 2))
    return Comparison(pair, final, a, b, gain, price, control_floor=min(margins))


def compare_pairs(build, offer, numbers):
    """Enumerate each distinct pair once. This is independent of UI availability."""
    held = build.weapons
    new = offer["id"]
    if (len(held) != 6 or build.slots != 6 or not family(new)
            or new in held and not new.endswith("_4") or offer.get("price", -1) < 0):
        return
    character = build.character
    if character == "character_wildling" and int(new[-1]) > 2:
        return
    for pair, count in Counter(held).items():
        if count < 2 or pair.endswith("_4") or (character == "character_wildling" and not pair.endswith("_1")):
            continue
        final = after_merge(held, pair) + (new,)
        if character == "character_pacifist":
            support = support_comparison(build, pair, final, offer["price"], numbers)
            if support:
                yield support
            continue
        if character == "character_generalist" and sum(numbers[w]["type"] for w in final) != 3:
            continue
        gains = []
        # Replacing two fast tier III guns by a IV and a I relies on
        # uninterrupted firing. Allow for time spent switching targets.
        # In Doctor's horde, IV dealt 1.50 times III's damage, below the
        # continuous estimate of 1.78. Check an extra ten-frame delay
        # for a lower-tier replacement before paying for a small gain.
        downgrade = numbers[new]["type"] and int(new[-1]) < int(pair[-1])
        delays = (.5, 1.5, 5., 1.) if downgrade else (.5, 1.5, 1.)
        for recovery in delays:
            baseline = evaluate(character, held, held, build.stats, numbers, recovery=recovery)
            result = evaluate(character, held, final, build.stats, numbers, recovery=recovery)
            gains.append(100 * (log(result.dps / baseline.dps) + log(result.health / baseline.health)))
        floor_gain = None
        if (min(gains) > 0 and family(pair) == family(new)
                and any(result.growth[k] + .02 < v for k, v in baseline.growth.items())):
            floor_gain = ethereal_floor(build, final, numbers)
        yield Comparison(pair, final, baseline, result, min(gains), offer["price"], floor_gain)


def eligible(build, offer, comparison):
    """Restrict manual purchases to modeled side effects and compatible builds."""
    name = offer["id"]
    if build.character == "character_pacifist":
        return (comparison.control_floor is not None and comparison.control_floor > 0
                and comparison.final[-1] == name and family(comparison.pair) == "hand"
                and (family(name) == "hand" or (family(name) == "taser" and build.wave >= 14)))
    if build.character in ("character_arms_dealer", "character_streamer",
                           "character_engineer", "character_vagabond", "character_gladiator",
                           "character_technomage", "character_cyborg"):
        return False
    guide = guide_for(build)
    allowed = guide.weapons.split() if guide else PROFILES[build.character].families
    if family(name) not in allowed:
        return False
    old, new = comparison.before, comparison.after
    if (build.character == "character_artificer" and family(name) == "nuclear_launcher"
            and family(comparison.pair) == "shredder"
            and all(family(w) in {"shredder", "fireball"} for w in build.weapons)):
        # One launcher replaces a Shredder. Five rapid weapons remain,
        # including every Fireball. Price the one lost Gun set level.
        lost = old.sets - new.sets
        return (new.health >= old.health and new.healing >= .90 * old.healing
                and not old.growth and lost["range"] <= 10 and not lost.keys() - {"range"}
                and comparison.conservative_gain >= 10.)
    # Never project a full-stack weapon as a free replacement for a
    # garden, turret, class threshold or passive stat farming source.
    if (new.health < old.health or new.healing < old.healing * .95
            or any(new.sets[k] < v for k, v in old.sets.items())):
        return False
    # The price gate still uses the immediate gain. Only relax the growth
    # veto if the projected advantage survives every tested opening.
    if (any(new.growth[k] + .02 < old.growth[k] for k in old.growth)
            and not (comparison.growth_floor is not None and comparison.growth_floor > 0)):
        return False
    if family(comparison.pair) != family(name):
        # Require at least as many copies of every weapon with a
        # non-damage effect until that effect can be priced reliably.
        return False
    return True


def harvest_return(wave, current, change, crown=False):
    """Incremental materials reaching a future shop. Wave 20 has no shop."""
    base, improved = int(current), int(current + change)
    growth = 13 if crown else 5
    total = 0
    for _ in range(wave + 1, 20):
        total += improved - base
        base += (max(0, base)*growth + 99)//100
        improved += (max(0, improved)*growth + 99)//100
    return total


def coupon_savings(wave, remaining, modifier, discount, wallets):
    """Optimistic gross savings if all remaining funds go to purchases.

    Recent first-shop wallets estimate the next ones. Ignore reroll fees
    and allow the entire balance. A coupon that still loses is a poor bet.
    """
    if not 0 < discount < 100 + modifier or wave > 19:
        return 0.
    recent = [wallets[n] for n in range(max(1, wave-2), wave+1) if n in wallets]
    if wave < 19 and not recent:
        return None
    available = max(0, remaining) + (19-wave) * sum(recent) / max(1, len(recent))
    return available * discount / (100 + modifier - discount)


def last_free_roll_value(paid, free, used, remaining, reduction):
    """Largest fee one extra free refresh could replace in the last shop."""
    # A free refresh delays all later fee increases by one. Charge only
    # the final avoided fee, even if several more purchases are possible.
    last = 0
    for i in range(max(0, 10 - used - free)):
        fee = reroll_fee(19, paid+i, 0, reduction)
        if remaining < 38:
            break
        last = fee
        remaining -= fee
    return last


def vampire_stats(permanent, missing):
    """Scenario at a given percentage of missing HP, starting from shop stats.

    Round the missing fraction to a whole percentage before applying
    each breakpoint. The wave-7 HUD at 25/29 showed +28 damage points,
    +4 life steal and +2 armor. Never add these to a combat HUD again.
    """
    if not 0 <= missing < 100:
        raise ValueError("missing HP percentage outside a living state")
    stats = Counter(permanent)
    points = floor(missing + .5)
    stats["percent_damage"] += 2 * points
    stats["lifesteal"] += points // 3
    stats["armor"] += points // 5
    return stats


def marginal_stats(build, change, numbers, *, cash=None, price=0, padding=False):
    """Log change in direct damage delivered before running out of health.

    Compare the same incoming pressure and four seconds to recover.
    No credit for healing at full health. Keep separate estimates for
    perfect uptime and a wounded fighter with occasional missed hits.
    """
    char = build.character
    before = build.stats
    after = before.copy()
    after.update(stat_gain(char, change))
    if char == "character_chunky" and cash is not None and (build.items.get("item_padding") or padding):
        before = before.copy()
        count = build.items.get("item_padding", 0)
        # Opening-wave estimate at the two resulting balances. Another
        # purchase or pickup can change the integer bracket again.
        for stats, wallet, copies in ((before, cash, count), (after, cash-price, count+int(padding))):
            bonus = 1.25 * copies * (max(0, wallet) // 80)
            if stats.get("hp_cap", 0) > 0:
                bonus = min(bonus, max(0, stats["hp_cap"]-stats["max_hp"]))
            stats["padding_hp"] = bonus
    current = evaluate(char, build.weapons, build.weapons, before, numbers)
    offered = evaluate(char, build.weapons, build.weapons, after, numbers)
    power = log(offered.dps/current.dps)
    defense = log(offered.health/current.health)

    def wounded(output, stats):
        hp = max(1, stats["max_hp"] + stats.get("padding_hp", 0))
        if char == "character_vampire":
            # Compare at the same missing-health fractions. Shields gain
            # damage from armor, and the life steal bonus depends on HP.
            # Give no recovery credit to fruit or negative regeneration.
            values = []
            for missing in (25, 50):
                blood = vampire_stats(stats, missing)
                new = evaluate(char, build.weapons, build.weapons, blood, numbers)
                available = 1 - missing / 100
                regen = max(0., blood["hp_regeneration"]) / 11.
                rate = 5. if build.items.get("item_torture") else regen + .6 * new.healing
                budget = min(1., available + min(.35, 4 * rate / hp))
                values.append(new.dps * new.health * budget)
            return (values[0] * values[1]) ** .5
        regen = 0 if char == "character_golem" else max(0, stats["hp_regeneration"]) / 11.
        rate = 5. if build.items.get("item_torture") else regen + output.healing * .6
        heals = min(.35 * hp, rate*4)
        dealt = output.dps * 4
        if char == "character_lich":
            dealt += hp * heals
        return dealt * output.health * (1 + heals/hp)

    recovery = log(wounded(offered, after) / wounded(current, before))
    gain = 100 * (.65*(power + defense) + .35*recovery)
    if change.get("harvesting"):
        returned = harvest_return(build.wave, build.stats["harvesting"],
                                  after["harvesting"]-build.stats["harvesting"],
                                  bool(build.items.get("item_crown")))
        # Discount future shop income with wave inflation. We can die
        # before collecting it, so count at most half of its buying power.
        gain += .10*returned/(1 + .13*((build.wave+20) / 2))
    return gain


def adjust_priority(build, choice, score, cash, numbers):
    """Blend measured loadout effects with the character's contextual priorities.

    Leave unmodeled effects (pierce, pet, turret and other procs), safety
    vetoes, objective bonuses and weapon slots to the existing policy.
    """
    if not numbers or score <= 0 or not build.weapons or family(choice.get("id", "")):
        return score
    char = build.character
    if char in {"character_pacifist", "character_wounded", "character_engineer", "character_streamer",
                "character_technomage", "character_artificer", "character_cyborg", "character_renegade",
                "character_saver", "character_masochist", "character_one_arm"}:
        return score
    keys = set(DAMAGE_STATS) | {"crit_chance", "attack_speed", "max_hp", "dodge", "armor",
                                "hp_regeneration", "lifesteal", "harvesting"}
    if char == "character_hunter":
        keys.add("range")
    if char == "character_golem" and build.stats.get("power_generators"):
        keys.add("speed")
    change = {k: delta for k, delta in stat_changes(choice).items() if k in keys and delta}
    if (char == "character_golem" and choice.get("id") == "item_power_generator"
            and any(e.get("key") == "stat_percent_damage" and e.get("stat_scaled") == "stat_speed"
                    and e.get("nb_stat_scaled") == 1 and e.get("value") == 1
                    for e in choice.get("effects", ()))):
        change["percent_damage"] = change.get("percent_damage", 0) + max(0, int(build.stats["speed"]))
    if not change:
        return score
    try:
        estimate = marginal_stats(build, change, numbers, cash=cash, price=choice.get("price", 0),
                                  padding=choice.get("id") == "item_padding")
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return score
    # Replace only the generic valuation of the same stat block. The
    # remaining value includes weapon synergy and non-stat item effects.
    # Generator damage is additional to the existing value of mobility.
    prior = build.score(dict(id="upgrade_effects", effects=[
        dict(key="stat_"+k, value=v) for k,v in change.items() if k != "speed"]))
    if prior < -500:
        return score
    discount = 1 if cash is None else 1 + choice["price"] / (43 * (1 + .13*build.wave))
    # Keep subjective weights explicit. Favor offense after the first
    # horde on Lich and when damage falls behind late-wave scaling.
    weight = .65 if char == "character_lich" and build.wave >= 8 else .45
    adjusted = score + weight * (max(-40., min(40., estimate)) - prior) / discount
    if char == "character_lich" and build.wave >= 8 and change.get("ranged_damage", 0) > 0:
        # Flat damage on rapid shots is the main way this build clears a
        # pursuer before it lands a second hit. Price that damage at full
        # health as well, when the heal-trigger contribution is zero.
        if build.stats["ranged_damage"] < .65 * build.wave:
            adjusted += .5 * max(0., estimate) / discount
    if char == "character_hunter" and change.keys() == {"harvesting"} and prior == build.score(choice):
        return 0.
    return max(0., adjusted) if cash is not None else adjusted

