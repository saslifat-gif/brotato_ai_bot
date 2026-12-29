"""Build targets for the remaining fresh Danger 5 matches.

Sources are individual pages linked from https://brotato-builds.com/characters.
Prefer a ranked Danger 5 entry. Otherwise use the featured guide through wave
20 only. The numbers below are local weights for the order of priorities,
not values published by the guide. Only native offers can be selected.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from brotato_ai.domain.bull import pursuit_margin_hp, saved_hp
from brotato_ai.domain.offense import ATTACK_BUILDS
from brotato_ai.domain.streamer import FULL_BALANCE, credit, permits_spend, withstands_three

from brotato_ai.ui.roster import RANGED, family
from brotato_ai.ui.smg_survival import reroll_fee, stat_changes


@dataclass(frozen=True)
class Guide:
    opening: str
    weapons: str
    stats: str
    items: str
    avoid: str = ""
    entry: str = ""

    def source(self, character):
        name = character.removeprefix("character_").replace("_", "-").title()
        path = f"build/{name}/{self.entry}" if self.entry else f"builds/{name}"
        return "https://brotato-builds.com/" + path


MASO_SCISSORS = Guide("scissors circular_saw", "scissors circular_saw",
    "hp_regeneration lifesteal armor max_hp crit_chance",
    "blood_donation barricade tentacle alien_magic sad_tomato shmoop coral bloody_hand "
    "potion medikit anvil",
    "weird_ghost chameleon torture tardigrade white_flag triangle_of_power",
    "7d7aef85-dc16-4b47-9796-fc2ca9b78d13")

SOLDIER_REVOLVER = Guide("revolver", "revolver",
    "ranged_damage crit_chance percent_damage attack_speed",
    "sharp_bullet community_support silver_bullet pumpkin bandana giant_belt",
    "power_generator estys_couch handcuffs ball_and_chain",
    "2128b226-70ce-4035-815b-1fe22b9b0ebd")

STREAMER_TOWERS = Guide("wrench", "wrench chainsaw", "engineering hp_regeneration max_hp",
    "turret turret_rocket turret_flame turret_healing turret_laser garden landmines coral "
    "pile_of_books clockwork_wasp padding nail estys_couch statue tyler improved_tools",
    "crystal triangle_of_power", "7f6d7f36-229f-4935-9ee8-89c4217bc4d4")
STREAMER_SLING = Guide("slingshot wrench", "slingshot",
    "ranged_damage attack_speed percent_damage crit_chance",
    "lens sharp_bullet small_magazine coffee community_support ugly_tooth alien_tongue "
    "sifds_relic giant_belt silver_bullet", "crystal triangle_of_power")

GUIDES = {"character_" + key: value for key, value in {
    # Six Scissors attempts stalled on sustained W16–17 pressure.
    # Follow the featured Axe route only through W20. A saved Scissors
    # game or a menu without the Axe still uses its original plan.
    "masochist": Guide("ghost_axe scissors circular_saw",
        "ghost_axe ghost_flint power_fist drill dextroyer scythe",
        "percent_damage melee_damage hp_regeneration engineering armor max_hp",
        "blood_donation bloody_hand mammoth fish_hook",
        "weird_ghost chameleon torture white_flag triangle_of_power"),
    "golem": Guide("spiky_shield", "spiky_shield", "armor max_hp attack_speed",
        "exoskeleton power_generator alien_eyes spicy_sauce warrior_helmet"),
    "brawler": Guide("claw", "claw", "attack_speed hp_regeneration dodge melee_damage",
        "retromations_hoodie bloody_hand coffee leather_vest peaceful_bee", "handcuffs triangle_of_power"),
    "bull": Guide("", "", "max_hp hp_regeneration dodge armor",
        "estys_couch clover defective_steroids potion plastic_explosive metal_plate "
        "tractor leather_vest warrior_helmet metal_detector little_muscley_dude cyclops_worm "
        "charcoal bag helmet gentle_alien", "triangle_of_power",
        entry="891eb0ef-3b30-479f-b8d7-7563dcc03a6c"),
    "arms_dealer": Guide("ghost_scepter", "ghost_scepter wrench taser knife power_fist slingshot",
        "speed luck harvesting elemental_damage", "turret sifds_relic scared_sausage garden"),
    "pacifist": Guide("hand", "hand taser", "harvesting dodge armor attack_speed hp_regeneration",
        "garden tentacle shackles extra_stomach"),
    "soldier": Guide("double_barrel_shotgun revolver", "double_barrel_shotgun",
        "ranged_damage attack_speed knockback hp_regeneration",
        "coil coral barricade jerky sharp_bullet tardigrade sifds_relic crystal",
        entry="08d8038e-a3ef-450f-98d9-915fd8585aa0"),
    "streamer": STREAMER_SLING,
    "generalist": Guide("ghost_axe ghost_scepter ghost_flint", "ghost_axe ghost_scepter ghost_flint",
        "melee_damage ranged_damage max_hp attack_speed crit_chance",
        "lost_duck black_belt hedgehog alien_eyes handcuffs", "baby_with_a_beard boxing_glove"),
    "chunky": Guide("chopper", "chopper", "max_hp luck armor",
        "dynamite extra_stomach garden plastic_explosive rip_and_tear spicy_sauce tree weird_food "
        "alien_eyes cauldron crystal",
        "ashes ball_and_chain blood_donation fairy handcuffs shackles alien_worm lumberjack_shirt",
        "01c3a7cb-e6c5-401d-9dab-92bc4723f24e"),
    "artificer": Guide("shredder", "shredder fireball nuclear_launcher",
        "elemental_damage attack_speed range",
        "hunting_trophy wolf_helmet snowball tardigrade giant_belt plastic_explosive"),
    "king": Guide("pistol", "pistol chain_gun gatling_laser", "max_hp ranged_damage luck",
        "broken_mouth gentle_alien baby_elephant cyberball baby_with_a_beard recycling_machine"),
    "technomage": Guide("wrench", "wrench fireball", "engineering elemental_damage attack_speed",
        "turret_rocket turret_flame pocket_factory scared_sausage garden greek_fire dynamite"),
    "vagabond": Guide("plank torch", "plank torch fireball nuclear_launcher plasma_sledgehammer "
        "flamethrower particle_accelerator icicle fighting_stick cacti_club flaming_brass_knuckles thunder_sword",
        "max_hp elemental_damage attack_speed armor speed", "eyes_surgery scared_sausage snake snowball",
        "wheat lost_duck"),
    "baby": Guide("stick", "stick", "melee_damage percent_damage crit_chance dodge armor", "anvil"),
    "beast_master": Guide("", "", "melee_damage elemental_damage engineering max_hp lifesteal armor",
        "lootworm bonk_dog ratzilla bot_o_mine doc_moth catling_gun blazemander jellyshield scapegoat"),
    "jack": Guide("icicle", "icicle", "attack_speed crit_chance elemental_damage range",
        "sharp_bullet pumpkin"),
    "vampire": Guide("spiky_shield", "spiky_shield", "armor max_hp attack_speed lifesteal percent_damage",
        "broken_mouth fertilizer celery_tea barnacle ritual alien_magic exoskeleton",
        entry="f51fc0c1-99cc-4b5c-871e-de22dc54ba48"),
    "lich": Guide("sharp_tooth", "sharp_tooth", "lifesteal max_hp armor attack_speed",
        "cake coffee sad_tomato defective_steroids snail"),
    "hunter": Guide("crossbow sniper_gun", "sniper_gun crossbow", "range ranged_damage crit_chance attack_speed luck",
        "anvil glasses baby_gecko sifds_relic hunting_trophy community_support crystal coupon "
        "grinds_magical_leaf lantern lucky_coin lucky_charm clover",
        "mastery ball_and_chain black_flag big_arms book", "de1eea54-5e5d-4e0e-b085-9357a81ac4bf"),
    "cryptid": Guide("dagger", "dagger shuriken", "luck crit_chance attack_speed melee_damage",
        "tree bag metal_detector coupon lucky_charm", "turret_rocket turret_flame"),
}.items()}


# Additional recommendations by phase. These supplement the short lists
# above. An item in a later section is not automatically safe at wave one.
STAGES = {
    "golem": ("metal_plate warrior_helmet exoskeleton", "power_generator alien_eyes spicy_sauce",
              "tardigrade medal tree warrior_helmet"),
    "brawler": ("peaceful_bee plant weird_food ugly_tooth",
                "retromations_hoodie coffee black_belt broken_mouth lemonade",
                "bloody_hand leather_vest mammoth rip_and_tear sunglasses"),
    "arms_dealer": ("garden scared_sausage", "turret sifds_relic leather_vest sad_tomato",
                    "turret_flame turret_healing turret_rocket sunglasses"),
    "pacifist": ("garden bag extra_stomach", "tentacle garden extra_stomach shackles",
                 "garden tentacle shackles"),
    "generalist": ("lost_duck propeller_hat hedgehog butterfly", "black_belt alien_eyes riposte scope",
                   "handcuffs claw_tree lens recycling_machine"),
    "chunky": ("tree weird_food lemonade garden extra_stomach cauldron",
               "broken_mouth defective_steroids little_muscley_dude metal_plate helmet warrior_helmet "
               "alien_baby dynamite plastic_explosive spicy_sauce alien_eyes crystal",
               "extra_stomach garden tree spicy_sauce rip_and_tear dynamite plastic_explosive alien_eyes "
               "cauldron stone_skin"),
    "artificer": ("tardigrade wolf_helmet snowball", "giant_belt tardigrade wolf_helmet turret_rocket",
                  "wolf_helmet snowball hunting_trophy"),
    "king": ("broken_mouth gentle_alien bag tree coupon baby_elephant cyberball fertilizer",
             "recycling_machine tentacle", ""),
    "technomage": ("turret garden pocket_factory", "turret_rocket turret_flame pocket_factory pile_of_books "
                   "explosive_shells", "scared_sausage greek_fire garden pocket_factory turret_rocket turret_flame"),
    "vagabond": ("scared_sausage snake toxic_sludge fuel_tank charcoal spicy_sauce dynamite",
                 "plastic_explosive honey candle eyes_surgery ice_cube fried_rice landmines",
                 "wolf_helmet gnome greek_fire sunken_bell frozen_heart"),
    "baby": ("butterfly boxing_glove coffee scar goat_skull claw_tree head_injury riposte leather_vest",
             "", "anvil mastery medal vigilante_ring tardigrade cape"),
    "beast_master": ("lootworm bonk_dog ratzilla bot_o_mine gentle_alien bag coupon metal_detector",
                     "doc_moth jellyshield scapegoat alloy gnome mammoth robot_arm helmet metal_plate warrior_helmet",
                     "power_generator glass_cannon triangle_of_power cyclops_worm vigilante_ring jetpack wings"),
    "jack": ("", "insanity glasses fuel_tank toxic_sludge", ""),
    "lich": ("cake coffee defective_steroids tree", "sad_tomato snail alien_baby metal_plate anvil",
             "greek_fire sifds_relic spicy_sauce garden giant_belt"),
}


def phase_items(character, wave):
    stage = 0 if wave <= 6 else 1 if wave <= 14 else 2
    return STAGES.get(character.removeprefix("character_"), ("", "", ""))[stage].split()


def guide_for(build):
    if build.character == "character_streamer" and build.weapons and not any(
            family(gun) == "slingshot" for gun in build.weapons):
        return STREAMER_TOWERS
    if build.character == "character_soldier" and any(
            family(gun) == "revolver" for gun in build.weapons):
        return SOLDIER_REVOLVER
    if build.character == "character_masochist" and any(
            family(gun) in ("scissors", "circular_saw") for gun in build.weapons):
        return MASO_SCISSORS
    return GUIDES.get(build.character)


def record(character, danger, objective=None):
    """Keep each run's target alongside the observations made with it."""
    guide = GUIDES.get(character)
    if not guide or objective or danger != 5:
        return None
    return dict(source=guide.source(character), opening=guide.opening.split(), weapons=guide.weapons.split(),
                preference="Lifat requested Slingshot" if guide is STREAMER_SLING else None,
                attack_first=character in ATTACK_BUILDS,
                stats=guide.stats.split(), core=guide.items.split(), avoid=guide.avoid.split(),
                stages=[phase_items(character, w) for w in (1, 7, 15)])


def opening(character, offered, picks):
    """Use only selectable equipment. Preserve a two-part opening when offered."""
    guide = GUIDES.get(character)
    if not guide:
        return None
    order = guide.opening.split()
    if picks:
        if character == "character_generalist":
            ranged = family(picks[0]) in RANGED
            order = [w for w in order if (w in RANGED) != ranged]
        if character == "character_vagabond":
            order = [w for w in order if all(family(p) != w for p in picks)]
    for wanted in order:
        matches = [w for w in offered if family(w) == wanted]
        if matches:
            return max(matches, key=lambda k: int(k[-1]))
    return None


def reserve(build):
    """Keep a working balance once Streamer's initial structures are running.

    The guide caps income at 25 per second. 834 is ceil(25 / .03).
    Accumulate the balance over the early shops. Wave 19 funds the boss.
    """
    if build.character != "character_streamer" or build.wave >= 19:
        return 0
    if guide_for(build) is STREAMER_SLING and len(build.weapons) < build.slots:
        return 0
    if len(build.weapons) < 5:
        return 0
    return min(FULL_BALANCE, max(0, build.wave-4)*210)


def arms_reserve(build, paid=0, free=0):
    """Cost estimate for filling the Arms Dealer's last three slots.

    Allow ceil(1.5 times wave) per weapon and one refresh for every
    two slots. Preserve the existing opening reserve at zero to two.
    Only apply to elective item purchases, never to the weapons or rolls.
    """
    missing = build.slots - len(build.weapons)
    if build.character != "character_arms_dealer" or not 1 <= missing <= 3:
        return 0
    w = build.wave
    cost = missing * ((3*w + 1)//2)
    count = max(0, (missing+1)//2 - free)
    return cost + sum(reroll_fee(w, paid+i, 0, build.stats["reroll_price_reduction"])
                      for i in range(count))


def streamer_target(build, card):
    """Preserve offers that can support the first sustained stop."""
    name = card["id"]
    if guide_for(build) is STREAMER_SLING:
        return name.startswith("weapon_slingshot_") or name.removeprefix("item_") in STREAMER_SLING.items.split()
    if name.startswith(("weapon_wrench_", "item_turret")) or name in {
            "item_tyler", "item_improved_tools", "item_tardigrade", "item_garden", "item_coral"}:
        return True
    if not name.startswith("item_"):
        return False
    d = stat_changes(card)
    return (d["engineering"] >= 2 or d["max_hp"] >= 3 and build.hp < 36
            or d["hp_regeneration"] >= 3 and build.stats["hp_regeneration"] < 15)


def streamer_purchase(build, ranked, cash, entry, protected, encounter):
    """Find a useful native purchase that a strict income target blocks."""
    if build.character != "character_streamer" or not protected or build.wave < 5:
        return None
    # At shop 6, 99 -> 69 preserved the next two-material credit.
    # Compare with entry so successive purchases cannot lower the floor.
    if (guide_for(build) is STREAMER_SLING and build.wave <= 10
            and entry < FULL_BALANCE and len(build.weapons) == build.slots):
        for value, action in ranked:
            card = action["choice"]
            name = card["id"]
            price = card.get("price", -1)
            if (value > 0 and action.get("enabled") and card.get("affordable")
                    and name in ("weapon_slingshot_1", "weapon_slingshot_2", "weapon_slingshot_3")
                    and name in build.weapons and 0 < price <= cash and cash - price < protected
                    and 2 * (cash - price) >= entry and credit(cash - price) == credit(entry)):
                return value, action
    # In 201310 four Wrenches, one shop turret and Landmines gave
    # 12 armor. Tyler later raised 18 to 20 with no base armor change.
    # With Garden and 3 base armor the wave 16 HUD showed 25 armor.
    # Tags alone are ambiguous (e.g. Improved Tools).
    armored = ("item_turret", "item_landmines", "item_tyler", "item_garden")
    structures = sum(family(x) == "wrench" for x in build.weapons)
    structures += sum(build.items.get(key, 0) for key in armored)
    if structures < 5:
        return None
    w = build.wave + 1
    incoming = w in (encounter.get("elite_waves") or ()) or w in (encounter.get("hordes") or ())
    armor = build.stats["armor"] + 2 * structures
    exposed = incoming and not withstands_three(build.hp, armor, w)
    support = None
    for value, action in ranked:
        card = action["choice"]
        name = card["id"]
        price = card.get("price", -1)
        # A native same-tier promotion changes one turret's firepower
        # without changing the number of structures or adding armor.
        wrench = name.startswith("weapon_wrench_")
        fills_slot = wrench and len(build.weapons) < build.slots
        promotes = (wrench and len(build.weapons) == build.slots
                    and name in build.weapons and name[-1] in "123")
        gives_armor = name in armored or fills_slot
        structure = gives_armor or promotes or name.startswith("item_turret_")
        if (value <= 0 or not action.get("enabled") or not card.get("affordable")
                or not (name.startswith("item_") or fills_slot or promotes) or not 0 < price <= cash
                or cash - price >= protected):
            continue
        d = stat_changes(card)
        after = armor + d["armor"] + 2 * gives_armor
        rescue = exposed and withstands_three(build.hp + d["max_hp"], after, w)
        early = (entry < FULL_BALANCE and build.wave <= 10 and streamer_target(build, card)
                 and (build.hp + d["max_hp"])*(15+after) >= build.hp*(15+armor))
        if not permits_spend(entry, cash - price, incoming=incoming,
                             structure=structure or early, rescues=rescue):
            continue
        if rescue:
            return value, action
        if support is None:
            support = value, action
    return support


def filling_slots(build):
    """Concentrate the first cheap shop rolls on builds needing many copies."""
    starters = {"character_masochist", "character_brawler", "character_golem", "character_vampire",
                "character_pacifist", "character_soldier", "character_streamer", "character_jack",
                "character_baby", "character_chunky", "character_lich", "character_generalist",
                "character_technomage", "character_artificer", "character_king"}
    return (build.character in starters and build.wave <= 7
            and len(build.weapons) < min(build.slots, build.wave+2, 6))


def starter_budget(build, choice, cash, rolls):
    """Preserve the cost of a common weapon during the first cheap rolls.

    This applies only to optional shop items. Levels and free finds still
    qualify. A defensive purchase that can save the next wave takes precedence.
    """
    if not filling_slots(build) or not choice.get("id", "").startswith("item_"):
        return False
    item = choice["id"].removeprefix("item_")
    if item == "coupon" and guide_for(build) is STREAMER_SLING:
        # Shop 2 left two materials after a coupon. The next Slingshot
        # cost 21 with only 15 available. Preserve one common weapon.
        cost = choice.get("price", 0)
        return cost > 0 and cash - cost < 18 + 3 * build.wave
    if item in ("blood_donation", "bloody_hand", "tardigrade", "coupon", "scar"):
        return False
    d = stat_changes(choice)
    if (build.hp < 12+build.wave*2 and d["max_hp"] > 0
            or build.wave >= 5 and build.stats["armor"] <= 0 and d["armor"] > 0):
        return False
    cost = choice.get("price", 0)
    if cost > cash:
        # Do not fill both locks when a specific weapon is still missing.
        return item not in guide_for(build).items.split()
    allowance = 4 if build.character == "character_jack" else 2
    return rolls < allowance and cost > 0 and cash-cost < 18+3*build.wave


def weapon_priority(build, name, prior):
    c, held, wave = build.character, build.weapons, build.wave
    key = family(name)
    if not key or not build.slots:
        return 0.
    tier = int(name[-1])
    auto = name in held and tier < 4
    if len(held) >= build.slots and not auto:
        return 0.
    targets = guide_for(build).weapons.split()
    counts = Counter(family(w) for w in held)
    if c == "character_arms_dealer":
        return prior + (49 if key in targets else 0)
    if key not in targets:
        # If the starter is still locked, a second copy of our real starter
        # can keep the build alive while the planned weapon is missing.
        if counts[key] and (auto or not any(counts[t] for t in targets)):
            return prior
        return 0.
    if c == "character_generalist":
        same = sum((family(w) in RANGED) == (key in RANGED) for w in held)
        if same >= 3 and not auto:
            return 0.
        target = dict(ghost_axe=2, ghost_flint=1, ghost_scepter=3)[key]
        if same < 3 and counts[key] >= target and wave < 8:
            return 0.
    if c == "character_vagabond":
        if counts[key] and not auto:
            return 0.
        # Four distinct weapons also amplify a new class. A blue or
        # better Quarterstaff as the fifth adds Medieval armor and dodge
        # while leaving a slot for a late explosive or elemental weapon.
        fifth_staff = key == "fighting_stick" and tier >= 2 and len(held) == 4
        # Otherwise reserve two slots for the explosive/elemental transition.
        if (key in ("icicle", "fighting_stick", "cacti_club", "torch", "flaming_brass_knuckles")
                and len(held) >= 4 and not auto and not fifth_staff and wave < 12):
            return 0.
    if c == "character_king":
        common = sum(w.endswith("_1") for w in held)
        if tier == 1 and common >= 2 and len(held) < build.slots:
            return 0.
    if c == "character_pacifist" and key == "taser" and (wave < 14 or counts[key] and not auto):
        return 0.
    if c == "character_cryptid" and key == "shuriken" and (wave < 14 or counts[key] >= 2 and not auto):
        return 0.
    if c == "character_streamer" and key == "chainsaw" and (wave < 7 or counts[key] >= 3 and not auto):
        return 0.
    if c == "character_technomage" and key == "fireball" and (wave < 8 or counts[key] and not auto):
        return 0.
    if c == "character_masochist":
        if key == "circular_saw" and counts["scissors"]:
            return 0.
        # With a free slot even an exact duplicate occupies a new slot.
        # At capacity a same-tier promotion preserves the weapon count.
        if key == "ghost_flint" and len(held) < build.slots and counts[key] >= 2:
            return 0.
        if key in ("power_fist", "drill") and wave < 7:
            return 0.
        if key in ("dextroyer", "scythe") and wave < 13:
            return 0.
    if (c == "character_soldier" and key == "double_barrel_shotgun"
            and len(held) >= build.slots and tier == 3 and auto):
        # The shotgun route uses the funds beyond tier III for stat rolls.
        return 0.
    if len(held) >= build.slots:
        return 37. + 9*tier
    return 112. + 8*tier + 11*(key == targets[0])


EARLY_ECONOMY = frozenset("scar bean_teacher alien_worm alien_tongue baby_squid black_belt penguin".split())
HEALING = frozenset("blood_leech butterfly mushroom bat plant snail warrior_helmet garden jerky tree "
                    "lemonade spicy_sauce weird_food cute_monkey".split())
WEIGHT = dict(hp_regeneration=2.6, lifesteal=4., armor=6., max_hp=2.8, crit_chance=1.7, knockback=1.45,
              dodge=2.2, speed=1.8, attack_speed=1.6, melee_damage=3.7, ranged_damage=8.,
              elemental_damage=5., engineering=5., range=.23, luck=1.3, harvesting=2., percent_damage=1.45)


def priority(build, choice, prior, cash):
    """Account for stat order, synergies and reserve before choosing a visible trade."""
    c, w, a = build.character, build.wave, build.stats
    guide = guide_for(build)
    if not guide:
        return prior
    name = choice.get("id", "")
    if family(name):
        return weapon_priority(build, name, prior)
    item = name.removeprefix("item_")
    if item in guide.avoid.split():
        return -1000 if cash is None else 0.
    if (c == "character_chunky" and item in ("plastic_explosive", "dynamite")
            and all(family(key) == "chopper" for key in build.weapons)):
        # Six Choppers and Alien Eyes have no blast to enlarge. Buy the
        # source first. Re-evaluate the modifier after every purchase.
        sources = ("item_spicy_sauce", "item_rip_and_tear", "item_turret_rocket",
                   "item_landmines", "item_bot_o_mine")
        if not any(build.items.get(key) for key in sources):
            return -1000. if cash is None else 0.
    # The roster prices periodic HP costs including the character's
    # recovery and trigger requirements. A rejected purchase has score
    # zero here. Do not turn it into a positive harvest or stat bonus.
    # Brawler has a separate late Bloody Hand test below.
    drain = item in ("blood_donation", "blood_bag", "bloody_hand") or any(
        e.get("key") == "lose_hp_per_second" for e in choice.get("effects", ()))
    if drain and (c, item) != ("character_brawler", "bloody_hand"):
        return prior
    d = stat_changes(choice)
    hp = build.hp + d["max_hp"]
    if hp < 10 and d["max_hp"] < 0:
        return prior
    price = choice.get("price", 0)
    scale = 1 if cash is None else 1 + max(0, price) / (43 * (1 + .13*w))
    synergy = item in guide.items.split()
    stage_item = item in phase_items(c, w)
    early = w < 8
    order = guide.stats.split()
    extra = 17. if stage_item else 0.
    if (c == "character_chunky" and item == "stone_skin"
            and any(e.get("key") == "stat_max_hp" and e.get("stat_scaled") == "stat_armor"
                    and e.get("value") == 1 and e.get("nb_stat_scaled") == 1
                    for e in choice.get("effects", ()))):
        # This card converts permanent Armor. Pass the conservative
        # one-for-one estimate through the guide's normal HP priority.
        # Leave the base score and attack speed cost unchanged.
        points = max(0, int(a["armor"]))
        if a.get("hp_cap", 0) > 0:
            points = min(points, max(0, a["hp_cap"] - build.hp))
        if not points:
            return -1000. if cash is None else 0.
        d["max_hp"] += points
    if item == "handcuffs" and prior <= -500:
        return prior
    if c == "character_pacifist" and item == "shackles" and (a["speed"] < 25 or w < 10):
        return prior
    if c == "character_arms_dealer":
        order = ("harvesting luck speed" if w <= 6 else
                 "armor hp_regeneration engineering max_hp speed elemental_damage").split()
    if c == "character_beast_master" and "pet" in choice.get("tags", ()):
        # Real pet offers carry the pet tag even when a new pet name is
        # absent from the guide. No weapons can substitute for these.
        if item in ("jellyshield", "scapegoat") and w < 5 and build.hp < 18:
            return prior
        return max(105. if w <= 6 else 68., prior)
    if c == "character_masochist":
        if d["speed"] < 0 and a["speed"] + d["speed"] < 0:
            return -1000 if cash is None else 0.
        if d["dodge"] > 0 and (name.startswith("upgrade_") or not synergy):
            # With 20 would-be contacts, three dodge points cost an
            # expected 0.6 damage stacks by the end of the wave. The
            # Potato also grants five damage points from the first hit,
            # attack speed, armor and healing. Keep pure dodge excluded.
            stack_cost = 20 * .05 * d["dodge"]
            if (d["percent_damage"] <= stack_cost or d["armor"] <= 0
                    or d["hp_regeneration"] <= 0 or d["attack_speed"] <= 0):
                return -100 if cash is None else 0.
            extra -= WEIGHT["percent_damage"] * stack_cost
        if name.startswith("upgrade_") and (d["ranged_damage"] or d["elemental_damage"]):
            return -100 if cash is None else 0.
        if guide is not MASO_SCISSORS:
            # The Ethereal set lowers armor and has no built-in leech.
            # Price a real hit and recovery. No credit for a future dodge.
            armor = a["armor"]
            after = armor + d["armor"]
            saved = 3*min(35, 2*w+5)*(after/(15+abs(after)) - armor/(15+abs(armor)))
            extra += WEIGHT["max_hp"] * saved + 1.5*d["lifesteal"]
            extra += 1.6*(min(40, a["speed"]+d["speed"]) - min(40, a["speed"]))
            # A heavy swing benefits from faster recovery even before
            # Ghost Flint earns speed. Keep the first few points valuable.
            extra += 1.45*(min(50, a["attack_speed"]+d["attack_speed"]) - min(50, a["attack_speed"]))
            if item in ("snail", "ugly_tooth") and not build.items[name]:
                extra += 12.
        if early:
            extra += 2.2*d["harvesting"] + 19*(item in EARLY_ECONOMY)
        elif (len(build.weapons) == 6 and a["hp_regeneration"] >= 20
              and all(family(x) == "scissors" for x in build.weapons)):
            # Each Scissors already has 40-60% life steal. Value the HP
            # saved in a four-contact burst against a buffed W17 pursuer
            # (35 raw). Use the continuous estimate here, retain the
            # rounded-up hit price for actual movement decisions.
            armor = a["armor"]
            after = armor + d["armor"]
            saved = 4*35*(after/(15+abs(after)) - armor/(15+abs(armor)))
            extra += WEIGHT["max_hp"] * saved
            # A four-contact burst in W16 can beat even 37 regen with
            # all six Scissors. Value extra HP until four 28-raw hits
            # fit, counting two seconds of passive recovery only. Use
            # the current armor so a mixed offer gets no double credit.
            recover = 2 * (a["hp_regeneration"] + 1.25) / 11.25
            needed = 4*28*(1 - armor/(15+abs(armor))) - recover
            extra += WEIGHT["max_hp"] * (min(needed, hp) - min(needed, build.hp))
            # A 40% bonus gives 630 px/s, enough to escape many of these
            # pursuers. Price speed costs as well as gains until then.
            extra += WEIGHT["speed"] * (min(40, a["speed"]+d["speed"]) - min(40, a["speed"]))
            if item in ("snail", "ugly_tooth") and not build.items[name]:
                extra += 12
        if item in HEALING:
            extra += 14
        if (cash is not None and len(build.weapons) < min(w+1, 5) and not synergy
                and item not in EARLY_ECONOMY and item not in HEALING
                and not (d["harvesting"] > 0 or d["max_hp"] > 0 or d["hp_regeneration"] > 0
                         or d["lifesteal"] > 0 or d["armor"] > 0)):
            # Two Scissors and two unrelated locked offers by wave six
            # left the build unable to heal from a full spread of swings.
            return 0.
        if item == "sad_tomato" and (hp < 36 or a["hp_regeneration"] < 20):
            return prior
    if c in ("character_golem", "character_vampire"):
        extra += 2.7*d["armor"]
        if early and c == "character_vampire":
            extra += 2*d["harvesting"] + 1.35*d["luck"]
        if not early and c == "character_vampire":
            order = "attack_speed armor max_hp percent_damage lifesteal".split()
            extra += .09*d["range"]
    if c == "character_brawler":
        if item == "bloody_hand" and (w < 12 or hp < 45 or a["hp_regeneration"] < 10 or build.items[name]):
            return prior
        if w < 7:
            order = "dodge hp_regeneration attack_speed melee_damage".split()
        elif w >= 14:
            order = "lifesteal max_hp armor crit_chance attack_speed dodge".split()
    if c == "character_bull":
        order = ("max_hp hp_regeneration armor" if w < 8 else "dodge hp_regeneration armor max_hp").split()
        mobility = pursuit_margin_hp(build, d, choice.get("effects", ()))
        extra += WEIGHT["max_hp"] * (saved_hp(build, choice, d) + mobility)
        if w >= 8:
            extra += 1.5 * min(max(0, 60-a["dodge"]), max(0, d["dodge"]))
        if item == "estys_couch" and a["speed"]+d["speed"] >= 0:
            return prior
    if c == "character_lich" and item == "sad_tomato" and (hp < 50 or a["lifesteal"] < 10):
        return prior
    if c in ("character_arms_dealer", "character_pacifist", "character_soldier") and w <= 10:
        extra += 1.7*d["harvesting"] + .7*d["luck"]
    if c == "character_jack":
        if w >= 10:
            order = "max_hp armor hp_regeneration speed attack_speed".split()
        elif len(build.weapons) < 6:
            order = "attack_speed range crit_chance elemental_damage".split()
        if (cash is not None and (d["engineering"] > 0 or d["dodge"] < 0 or d["armor"] < 0)):
            return 0.
    if c == "character_baby" and w >= 6 and a["armor"] < 25:
        order = "armor melee_damage dodge percent_damage crit_chance".split()
    if c == "character_vagabond" and a["armor"] < 0:
        extra += 6*min(-a["armor"], d["armor"])
    if c == "character_king" and name.startswith("item_") and not build.items[name]:
        if choice.get("tier") == 0:
            # The penalty applies only once per distinct tier I item.
            if hp-2 < 10 or (not synergy and not stage_item and d["max_hp"] < 3):
                return -1000. if cash is None else 0.
            extra -= 2*WEIGHT["max_hp"]
    if c == "character_cryptid":
        # Preserve living trees until the late crate phase of this guide.
        if w < 14 and item in ("lootworm", "turret_rocket", "turret_flame"):
            return -1000. if cash is None else 0.
        if d["lifesteal"] > 0 and a["lifesteal"] + d["lifesteal"] <= 0:
            extra -= 4.9*d["lifesteal"]
    # Linear priority near zero, declining near a useful target or cap.
    caps = dict(crit_chance=90, dodge=70 if c == "character_cryptid" else 60, harvesting=65,
                max_hp=110, armor=22, lifesteal=25, hp_regeneration=50, luck=65, attack_speed=100)
    if c == "character_baby":
        caps["armor"] = 30
    if c == "character_soldier":
        # The native shop starts at 50/50 on the first wave before any
        # upgrades, so the guide's additional 50 points bring both to 100.
        caps.update(ranged_damage=20, crit_chance=70, percent_damage=100, attack_speed=100,
                    max_hp=70, lifesteal=10, dodge=30, speed=20)
        if guide is not SOLDIER_REVOLVER:
            caps.update(ranged_damage=25, attack_speed=120)
            d["knockback"] = sum(e["value"] for e in choice.get("effects", ())
                                 if e.get("key") == "knockback" and not e.get("stat_scaled")
                                 and isinstance(e.get("value"), (int, float)))
            # Each Coil converts one point of knockback to one damage point.
            extra += WEIGHT["percent_damage"] * d["knockback"] * (
                build.items["item_coil"] + int(item == "coil"))
            if w <= 5 and item == "alien_tongue":
                extra += 17
        if any(d[k] > 0 for k in ("elemental_damage", "engineering")) or item.startswith("turret"):
            return 0. if cash is not None else -40.
    for i, stat in enumerate(order):
        if stat == "harvesting" and w >= 15:
            continue
        cap = caps.get(stat, 1000)
        gain = min(cap, a[stat]+d[stat])-min(cap, a[stat])
        extra += WEIGHT[stat] * gain * max(.35, 1.15-.16*i)
    if synergy:
        # Decline income-only offers once there is no time to spend the return.
        if item in ("coupon", "bag", "anvil", "tractor", "fertilizer", "lootworm") and w >= 17:
            return prior
        extra += 37 if not build.items[name] else 24
    if cash is not None and prior <= 0 and not synergy and extra < max(10, .3*price/(1+.13*w)):
        return 0.
    if c == "character_arms_dealer" and cash is not None and len(build.weapons) < 3 and cash-price < 30+8*w:
        return 0.
    value = max(prior, 0.) if synergy else prior
    return max(0., value + extra/scale) if cash is not None else value + extra
