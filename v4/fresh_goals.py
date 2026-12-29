"""Preferences for reaching character unlocks through normal shop selections."""
from brotato_ai.ui.demon_axe import DemonBuild
from brotato_ai.ui.smg_survival import stat_changes

OBJECTIVES = {
    "growth": "争取第6波前升到10级",
    "range": "争取把射程加到300",
    "speed": "争取把移速加到50%",
    "structures": "找炮塔，兼顾远程伤害",
    "health": "争取把生命上限堆到100",
    "harvest": "争取把收获堆到200",
    "dodge": "争取把闪避堆到60%",
    "leech": "争取把吸血堆到40%",
    "workshop": "用扳手凑出五座炮塔",
    "tools": "凑六把吃工程加成的武器，解锁布雷机器人",
    "negative_regen": "目标是生命再生降到负5",
    "bait": "凑两份诱饵解锁渔夫，留神冲锋",
    "bank": "攒够三千材料再大采购",
    "trees": "尽量留下十棵树",
    "elemental": "攒元素伤害，找机械装置",
    "recycle": "留下树枝，回收十二把备用武器",
    "reckless": "争取以一点生命结束一波，解锁魔像",
    "explosion": "公牛靠挨打引爆，优先再生和爆炸范围",
}

# Stop shopping for a threshold once the game has registered the challenge.
# Workshop, growth and structures can each earn several rewards in one run.
ONE_TIME_GOALS = {
    "negative_regen": "chal_dying", "leech": "chal_blood_drinker",
    "dodge": "chal_hallucination", "range": "chal_perfect_vision",
    "speed": "chal_fast", "health": "chal_robust", "harvest": "chal_agriculture",
    "trees": "chal_forest", "elemental": "chal_magic_and_machinery",
    "tools": "chal_bot_o_mine",
    "bait": "chal_baited", "bank": "chal_hoarder", "reckless": "chal_reckless",
}


def horde_bonus(build, choice, cash):
    # Wave 11 pursuers closed on a 21% speed build at 600 vs 544 px/s.
    # More foot speed, armor and damage help a full SMG set keep its lead.
    if choice.get("id", "").startswith("weapon_"):
        return 0.
    d = stat_changes(choice)
    a = build.stats

    def gain(key, target):
        return min(target, a[key] + d[key]) - min(target, a[key])

    bonus = gain("speed", 35) * (1.65 if a["speed"] >= 15 else .85)
    bonus += gain("armor", 6) * 3.1 + gain("ranged_damage", 16) * 3
    bonus += gain("attack_speed", 25) * .48
    if cash is None:
        return bonus
    return bonus / (1 + max(0, choice.get("price", 0)) / (43 * (1 + build.wave * .13)))


def preferred_opening(goal, offered):
    if goal == "tools":
        return next((w for w in ("weapon_screwdriver_1", "weapon_plank_1") if w in offered), None)
    if goal == "workshop" and "weapon_wrench_1" in offered:
        return "weapon_wrench_1"
    return None


def harvest_target(build, choice, change):
    """Value the Farmer unlock by the final shop, including passive growth."""
    current = int(build.stats["harvesting"])
    crown = bool(build.items.get("item_crown"))
    offered_crown = choice.get("id") == "item_crown"
    if current >= 200 or (not change and not offered_crown):
        return 0.

    def projected(start, boosted):
        rate = 13 if boosted else 5
        for _ in range(build.wave + 1, 20):
            start += (max(0, start) * rate + 99) // 100
        return start

    before = projected(current, crown)
    after = projected(current + change, crown or offered_crown)
    if before >= 200:
        return 0. if after >= 200 else -28.
    if after >= 200:
        # Even wave 19 can put us over. Recheck actual stats after buying.
        return 30. + min(12., 1.9 * max(0, change))
    if build.wave >= 16 and (build.wave == 19 or after < 200 - 18*(19-build.wave)):
        return 0.
    if offered_crown:
        return min(20., max(0, after - before) * .4)
    return 1.9 * change


def preference(goal, build, choice):
    """Bonus to a normal score. Never replace native affordance or safety checks."""
    if not goal or choice.get("id", "").startswith("weapon_"):
        return 0.
    stats, wave = build.stats, build.wave
    d = stat_changes(choice)

    def towards(key, limit, scale):
        if stats[key] >= limit:
            return 0.
        crossing = stats[key] + d[key] >= limit
        return min(d[key], limit - stats[key]) * scale + (11 if crossing else 0)

    if goal == "growth" and wave <= 5:
        xp = sum(e.get("value", 0) for e in choice.get("effects", ()) if e.get("key") == "xp_gain")
        return min(xp, 50) + max(0, d["harvesting"]) * 1.3
    if goal in ("growth", "speed"):
        # Mutant has plenty of level-ups, so spend some on mobility after
        # the XP challenge. Its benefit tails off at the requested threshold.
        return towards("speed", 50, 2.75 if stats["speed"] >= 20 else 1.65)
    if goal == "range":
        return towards("range", 300, .55 if wave >= 5 else .32)
    if goal == "tools":
        return towards("engineering", 30, 1.15)
    if goal in ("structures", "elemental", "workshop"):
        item = choice.get("id", "")
        if item.startswith("item_turret") or item in ("item_pocket_factory", "item_landmines",
                                                       "item_bot_o_mine", "item_garden", "item_tyler"):
            return 48.
        if goal == "workshop":
            return towards("engineering", 20, 1.1)
        return towards("elemental_damage" if goal == "elemental" else "ranged_damage", 10, 1.5)
    if goal == "negative_regen" and stats["hp_regeneration"] > -5:
        return -13 * d["hp_regeneration"]
    if goal == "bank" and wave <= 10:
        return towards("harvesting", 55, 1.25)
    if goal == "trees" and choice.get("id") == "item_tree":
        return 45.
    if goal == "health":
        return towards("max_hp", 100, 2.55)
    if goal == "harvest":
        return harvest_target(build, choice, d["harvesting"])
    if goal == "dodge":
        return towards("dodge", 60, 2.55)
    if goal == "leech":
        return towards("lifesteal", 40, 4.5)
    return 0.


def rank(goal, build, choice, cash=None, *, slow_earned=False):
    name = choice.get("id", "")
    if (goal == "reckless" and getattr(build, "character", "") == "character_apprentice"
            and build.wave <= 7):
        # Apprentice loses net max HP on each level. Once its cap reaches
        # one, a fruit cannot undo the challenge. Recover at the first
        # upgrade after that wave, or when the native challenge is saved.
        hp_gain = stat_changes(choice)["max_hp"]
        if name == "item_tardigrade":
            return 97.
        if hp_gain > 0 and (cash is not None or build.hp > 1):
            return 0. if cash is not None else -50.
        if (name in ("item_duct_tape", "item_leather_vest", "item_injection")
                and len(build.guns) >= 4 and hp_gain < 0 and build.hp + hp_gain >= 1):
            return 43.
    if goal == "trees" and name in ("item_lootworm", "item_lumberjack_shirt", "item_pocket_factory"):
        return 0 if cash is not None else -1000
    if goal == "reckless" and isinstance(build, DemonBuild) and build.wave <= 2:
        # Stop at one maximum HP only once the early build can clear a wave.
        # With a one-HP cap a fruit cannot accidentally spoil the challenge.
        # Shop affordability and the strictly positive balance still apply.
        if (cash is not None and name == "weapon_ghost_axe_1" and 2 <= len(build.guns) < 6
                and choice.get("price", 0) > 0 and build.hp - choice["price"] == 1):
            return 130.
        if (cash is not None and len(build.guns) >= 3 and name.startswith("item_")
                and 0 < choice.get("price", 0) == build.hp - 1
                and not stat_changes(choice)["max_hp"] and build.score(choice) >= 6):
            return 75.
    if goal == "recycle" and cash is not None and name.startswith("weapon_"):
        price = choice.get("price", -1)
        if not name.startswith("weapon_stick_"):
            if (getattr(build, "character", "") == "character_multitasker"
                    and 3 <= len(build.guns) < 12 and name.endswith("_1")
                    and all(w.startswith("weapon_stick_") for w in build.weapons)
                    and 0 <= price <= min(cash - 12, 34 + 4 * build.wave)):
                return 70 - .35 * price
            return 0.
        if len(build.guns) == 11 and build.wave < 15:
            return 0.
    if goal == "workshop":
        if name.startswith("weapon_") and not name.startswith("weapon_wrench_"):
            return 0 if cash is not None else -1000
        speed = build.stats["speed"]
        if not slow_earned and speed > -20 and build.wave < 15:
            # The generic shop avoids any speed loss below +2. Old already
            # starts at -10. Prefer slowdowns that also protect the player
            # or scale the turrets, then buy speed again after the unlock.
            slower = {"item_statue": 38, "item_estys_couch": 43, "item_barricade": 29,
                      "item_helmet": 19, "item_campfire": 17, "item_bag": 18,
                      "item_ugly_tooth": 41, "item_snail": 44, "item_reinforced_steel": 33,
                      "item_warrior_helmet": 39}
            if name in slower:
                return float(slower[name])
            if stat_changes(choice)["speed"] > 0:
                return 0.
    if goal == "tools" and name.startswith("weapon_"):
        # Wrench swings scale only with melee damage. Their engineering-
        # scaled turrets do not count toward Bot-o-Mine's six weapons.
        if not name.startswith(("weapon_screwdriver_", "weapon_plank_")):
            return 0 if cash is not None else -1000
    if goal == "bait" and name == "item_bait" and build.items[name] < 2:
        # One-Armed has just one slot. Its preferred shop tag matches
        # Bait and every pellet benefits from the doubled damage bonus.
        single = (getattr(build, "character", "") == "character_one_arm"
                  and len(build.guns) == 1 and build.guns[0] >= 2
                  and build.weapons[0].startswith("weapon_double_barrel_shotgun_"))
        ready = len(build.guns) >= 5 or single
        last_chance = (build.wave == 19 and build.items[name] == 1 and build.hp >= 60
                       and build.stats["armor"] >= 9)
        if ready and build.hp >= 28 and (build.wave < 19 or last_chance):
            return 58.
    score = build.score(choice) if cash is None else build.buy_priority(choice, cash)
    bonus = preference(goal, build, choice)
    if cash is None or not bonus:
        return score + bonus
    price = choice.get("price", -1)
    if price < 0 or build.score(choice) < -500:
        return score
    if bonus > 0 and score <= 0 and build.wave <= 3 and len(build.guns) < 4 and bonus < 15:
        return score
    return score + bonus / (1 + price / (43 * (1 + build.wave * .13)))
