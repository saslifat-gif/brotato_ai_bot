"""Character preferences for the live Crash Zone roster.

A preference list breaks ties between offers on the current save. Only a
visible native weapon cell can be chosen, including on a second pick.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from brotato_ai.domain.bull import explosion_points
from brotato_ai.ui.smg_survival import Build, stat_changes

GUNS = "smg double_barrel_shotgun slingshot revolver shredder pistol"
STICKS = "stick spear fighting_stick ghost_axe hatchet fist scissors"
SPELLS = "taser icicle lightning_shiv wand torch flamethrower fireball"
KING_ITEM_HP = {0: -2, 3: 5}


@dataclass(frozen=True)
class Plan:
    stat: str
    order: str
    slots: int = 6

    @property
    def families(self):
        return self.order.split()


def gun(order=GUNS, slots=6):
    return Plan("ranged_damage", order, slots)


def melee(order=STICKS, slots=6):
    return Plan("melee_damage", order, slots)


def spell(order=SPELLS):
    return Plan("elemental_damage", order)


PROFILES = {"character_"+key: plan for key, plan in {
    "brawler": melee("fist flaming_brass_knuckles claw power_fist hand"),
    "crazy": melee("knife shuriken scissors lightning_shiv dagger"),
    "mage": spell(),
    "chunky": gun("slingshot smg double_barrel_shotgun potato_thrower pistol"),
    "old": gun("double_barrel_shotgun smg slingshot revolver"),
    "lucky": melee("stick spear fighting_stick chopper slingshot"),
    "mutant": gun(),
    "generalist": gun("smg double_barrel_shotgun spear stick ghost_axe slingshot"),
    "loud": gun(),
    "multitasker": melee(STICKS, 12),
    "wildling": melee(),
    "pacifist": melee("hand taser fist spiky_shield"),
    "gladiator": melee("spear sword circular_saw ghost_axe scissors fist jousting_lance lightning_shiv knife"),
    "saver": gun(),
    "sick": gun("smg medical_gun double_barrel_shotgun slingshot"),
    "farmer": melee("pruner spear stick scissors"),
    "ghost": melee("ghost_axe ghost_flint ghost_scepter"),
    "speedy": melee("jousting_lance spear fighting_stick ghost_axe stick"),
    "engineer": Plan("engineering", "wrench screwdriver plank"),
    "explorer": melee("stick spear chopper hatchet"),
    "doctor": gun("medical_gun scissors"),
    "hunter": gun("crossbow shuriken sniper_gun smg"),
    "artificer": gun("shredder rocket_launcher nuclear_launcher plank"),
    "arms_dealer": gun(),
    "streamer": Plan("engineering", "wrench screwdriver plank"),
    "cyborg": gun("wrench smg screwdriver double_barrel_shotgun"),
    "glutton": melee("pruner chopper spear stick"),
    "jack": gun("laser_gun revolver smg double_barrel_shotgun"),
    "lich": gun("smg slingshot medical_gun double_barrel_shotgun"),
    "apprentice": gun(),
    "cryptid": melee("stick spear ghost_axe hand"),
    "fisherman": melee("spear stick ghost_axe"),
    "golem": melee("spiky_shield rock spear stick fist"),
    "king": gun(),
    "renegade": gun("smg double_barrel_shotgun shredder revolver"),
    "one_arm": gun("double_barrel_shotgun smg shredder slingshot", 1),
    "bull": melee("", 0),
    "soldier": gun(),
    "masochist": melee("ghost_axe scissors spear rock"),
    "knight": melee("sword spear spiky_shield ghost_axe scissors"),
    "baby": gun(GUNS, 24),
    "vagabond": melee("spear scissors hand sword circular_saw jousting_lance fist"),
    "technomage": spell(),
    "vampire": melee("stick sharp_tooth scissors spear ghost_axe"),
    "beast_master": gun("", 0),
    "wounded": gun(),
}.items()}

WEAPON_ID = re.compile(r"weapon_([a-z0-9_]+)_([1-4])")
RANGED = frozenset((GUNS + " medical_gun crossbow laser_gun rail_gun taser icicle wand "
                    "fireball flamethrower rocket_launcher nuclear_launcher ghost_scepter "
                    "chain_gun minigun sniper_gun potato_thrower obliterator").split())
ELEMENTAL_HITS = frozenset((
    "fireball flamethrower icicle nuclear_launcher particle_accelerator plank "
    "plasma_sledgehammer taser thunder_sword torch wand lightning_shiv flaming_brass_knuckles"
).split())


# Vagabond counts every weapon towards each distinct set present. A hand,
# for instance, supplies both dodge and harvesting when neither is covered.
SET_BONUSES = {
    "primitive": (13, "spear rock stick sharp_tooth torch fighting_stick"),
    "blade": (16, "sword circular_saw thunder_sword chopper vorpal_sword"),
    "medieval": (14, "sword jousting_lance spiky_shield fighting_stick flail vorpal_sword"),
    "support": (10, "hand pruner taser"),
    "unarmed": (13, "hand fist flaming_brass_knuckles power_fist claw cestus"),
    "medical": (7, "scissors circular_saw medical_gun"),
    "precise": (9, "scissors sharp_tooth knife lightning_shiv shuriken dagger claw"),
    "blunt": (7, "rock hammer spiky_shield cestus"),
    "heavy": (11, "hammer flail"),
}
SET_MEMBERS = [(bonus, frozenset(members.split())) for bonus, members in SET_BONUSES.values()]


def family(weapon):
    match = WEAPON_ID.fullmatch(weapon)
    return match[1] if match else ""


def preferred(character, available, picks=()):
    """Choose from actual starting cells. Generalist needs both weapon types."""
    plan = PROFILES[character]
    options = [w for w in available if family(w)]
    if not options or not plan.slots:
        return None
    priority = plan.families
    if character == "character_generalist" and picks:
        priority = STICKS.split() if family(picks[0]) in RANGED else GUNS.split()
    if character in ("character_gladiator", "character_vagabond"):
        unused = [w for w in options if w not in picks]
        options = unused or options
    order = list(dict.fromkeys(priority + GUNS.split() + STICKS.split() + SPELLS.split()))
    return min(options, key=lambda w: (order.index(family(w)) if family(w) in order else len(order),
                                       -int(w[-1]), w))


def inventory_ok(character, weapons):
    plan = PROFILES[character]
    if not plan.slots:
        return not weapons
    if not weapons:
        return character == "character_arms_dealer"
    return len(weapons) <= plan.slots and all(WEAPON_ID.fullmatch(w) for w in weapons)


def main_stat(character, weapons):
    """Some equipped weapons scale differently from the character's default."""
    counts = Counter(family(w) for w in weapons)
    if character == "character_streamer" and counts["slingshot"]:
        return "ranged_damage"
    if character == "character_bull":
        return "melee_damage"
    if character == "character_cyborg":
        # Ranged damage also feeds the second half of the wave. Adding
        # another wrench must never switch the plan to flat melee gains.
        return "ranged_damage"
    if character in ("character_engineer", "character_streamer", "character_technomage"):
        return "engineering" if counts["wrench"] or counts["screwdriver"] else PROFILES[character].stat
    if counts:
        top = counts.most_common(1)[0][0]
        if top in ("icicle", "wand", "taser", "torch", "lightning_shiv", "flamethrower", "fireball"):
            return "elemental_damage"
        if top in ("wrench", "screwdriver"):
            return "engineering"
        if top == "shuriken":
            return "melee_damage"
        return "ranged_damage" if top in RANGED else "melee_damage"
    return PROFILES[character].stat

@dataclass
class RosterBuild(Build):
    character: str
    weapons: tuple[str, ...]
    slots: int
    streamer_reserve_cap: int = 834

    @classmethod
    def from_state(cls, character, wave, stats, items, hp, build):
        names = tuple(w["id"] for w in build.get("weapons", ()))
        tiers = tuple(int(w[-1]) for w in names if family(w))
        slots = PROFILES[character].slots
        if character == "character_baby":
            # Baby's level in the save starts at zero. The native slot
            # effect already includes the first weapon and all upgrades.
            unlocked = build.get("weapon_slots") or stats.get("weapon_slot")
            if not unlocked:
                unlocked = min(slots, stats.get("level", wave) + 1)
            slots = max(len(names), int(unlocked), 1)
        if character == "character_bull" and build.get("native_stats"):
            stats = stats.copy()
            stats["explosion_damage"] = sum(explosion_points(o.get("effects", ()))
                                            for o in build.get("items", ()))
        if character == "character_king" and build.get("native_stats"):
            # Native shop HP is before the bonus for different item types.
            # Weapons and repeated copies do not change it. The displayed
            # damage and attack speed already include weapon tier effects.
            distinct = {x["id"]: x.get("tier") for x in build.get("items", ())
                        if x.get("id", "").startswith("item_")}
            hp = max(1, hp + sum(KING_ITEM_HP.get(t, 0) for t in distinct.values()))
            stats = stats.copy()
            stats["max_hp"] = hp
        if character == "character_renegade":
            # The shop reports base damage (-79% with six different
            # common items), while combat includes their bonus (-67%).
            # Keep the raw menu state unchanged between transactions.
            commons = {i["id"] for i in build.get("items", ())
                       if i.get("tier") == 0 and i.get("id", "").startswith("item_")}
            stats = stats.copy()
            stats["percent_damage"] += 2 * len(commons)
        if (character == "character_golem" and build.get("native_stats")
                and items.get("item_power_generator")):
            # Native shop damage includes the flat penalty. The permanent
            # speed conversion is applied only when combat begins.
            stats = stats.copy()
            stats["power_generators"] = items["item_power_generator"]
        cap = build.get("hp_cap") or stats.get("hp_cap", 0)
        if cap > 0 and items.get("item_handcuffs"):
            # Shop max HP includes gains from Scepters even after the
            # player has capped HP. Preserve any excess for future costs.
            stats = stats.copy()
            stats["hp_cap"] = cap
            stats["hp_excess"] = max(0, hp-cap)
            hp = stats["max_hp"] = min(hp, cap)
        return cls(wave, tiers, stats, items, hp, character, names, slots)

    def at_hp_cap(self):
        return bool(self.items.get("item_handcuffs") and 0 < self.stats.get("hp_cap", 0) <= self.hp)

    def torture_offer(self, choice):
        """Suppress unusable healing in Arms Dealer's ordinary item offers.

        Keep weapons, their set bonuses and the offensive stat links on
        Sharp Tooth and Scythe. Never mutate the actual native button.
        """
        if (self.character != "character_arms_dealer" or not self.items.get("item_torture")
                or family(choice.get("id", ""))):
            return choice
        if choice.get("id") in {"item_cute_monkey", "item_lemonade", "item_weird_food",
                                "item_turret_healing"}:
            return None
        if (choice.get("id") == "item_garden" and not self.items.get("item_spicy_sauce")
                and not self.items.get("item_extra_stomach")):
            return None
        ignored = {"stat_hp_regeneration", "consumable_heal", "heal_when_pickup_gold"}
        if not any(family(k) in {"sharp_tooth", "scythe"} for k in self.weapons):
            ignored.add("stat_lifesteal")
        effects = choice.get("effects", ())
        kept = [e for e in effects if e.get("key") not in ignored
                or e.get("stat_scaled") or e.get("custom_key")]
        if len(kept) == len(effects):
            return choice
        return dict(choice, effects=kept) if kept else None

    def capped_offer(self, choice):
        """Credit HP only up to the cap, preserving mixed offers and costs."""
        if not (self.items.get("item_handcuffs") and self.stats.get("hp_cap", 0) > 0):
            return choice
        delta = stat_changes(choice)["max_hp"]
        cap = self.stats["hp_cap"]
        new = min(cap, self.hp + self.stats.get("hp_excess", 0) + delta)
        effects = choice.get("effects", ())
        # Padding's second effect adds floor(materials/80) HP. Once flat
        # HP fills the cap, *every* nonnegative balance adds zero combat HP.
        # Do not strip scaling with other signs or unknown mechanics.
        kept = [e for e in effects if not (
            new == cap and e.get("key") == "stat_max_hp" and not e.get("custom_key")
            and e.get("stat_scaled") == "materials"
            and isinstance(e.get("nb_stat_scaled"), (int, float)) and e["nb_stat_scaled"] > 0
            and isinstance(e.get("value"), (int, float)) and e["value"] > 0)]
        if new == self.hp + delta and len(kept) == len(effects):
            return choice
        effects = [e for e in kept if e.get("key") != "stat_max_hp"
                   or e.get("stat_scaled") or e.get("custom_key")]
        if new != self.hp:
            effects.append(dict(key="stat_max_hp", value=new-self.hp))
        return dict(choice, effects=effects)

    def weapon_score(self, choice):
        name = choice["id"]
        base = family(name)
        if not base or self.slots == 0:
            return -1000
        c = self.character
        tier = int(name[-1])
        if c == "character_wildling" and (tier > 2 or (tier == 2 and len(self.weapons) >= self.slots)):
            return -1000
        seen = Counter(family(w) for w in self.weapons)
        merge = tier < 4 and name in self.weapons
        if len(self.weapons) >= self.slots and not merge:
            return -1000
        if c == "character_arms_dealer":
            # Weapons expire after combat. Always rebuild before spending
            # the rest of the money, even with unrelated weapon sets.
            return (95 if len(self.weapons) < 4 else 35) + tier*8 + 6*int(base in RANGED)
        different = c in ("character_gladiator", "character_vagabond")
        if different and seen[base] and len(self.weapons) < self.slots:
            return -1000
        if c == "character_generalist":
            limit = 3
            count = sum((family(w) in RANGED) == (base in RANGED) for w in self.weapons)
            if count >= limit and not merge:
                return -1000
        if (c in ("character_wildling", "character_multitasker", "character_lucky", "character_vampire",
                  "character_cryptid") and seen["stick"] and base != "stick"):
            # Each new stick improves the existing ones as well. Reserve
            # slots while the shop is still offering cheap duplicates.
            if self.wave < 8 or (seen["stick"] >= self.slots - 2 and self.wave < 12):
                return -1000
        if merge and (len(self.weapons) >= self.slots or different or
                      c == "character_generalist" and count >= 3):
            return (0, 16, 23, 32)[tier] + (3 if self.wave < 10 else 0)
        if c == "character_cyborg" and base in PROFILES[c].families:
            # Start with the minigun. Fill the weaker half of the wave
            # first if both sides are available at the same shop.
            tools = seen["wrench"] + seen["screwdriver"]
            guns = len(self.weapons) - tools
            devices = tools + sum(n for key,n in self.items.items() if key.startswith("item_turret"))
            if base in ("wrench", "screwdriver"):
                return (115 if devices < 2 else 78 if guns >= 2 else 58) + 8*tier + 8*(base == "wrench")
            if self.wave < 7 and len(self.weapons) == 5 and devices == 0 and guns >= 4:
                return -1000
            return (107 if guns < 3 else 80) + 8*tier + 6*(base == "smg")
        if seen[base]:
            return 98 + 8*tier
        if c == "character_pacifist" and seen["hand"]:
            # Hands give both the support and unarmed set bonuses. A taser
            # still adds support and slows a pursuer during a long escape.
            if base == "taser" and self.wave >= 5 and seen["hand"] >= 3:
                return 55 + 6*tier
            if self.wave < 9:
                return -1000
        plan = PROFILES[c]
        preferred_set = plan.families
        if different:
            if base in RANGED:
                return -1000
            value = 68 + 9*tier + 12*int(base in preferred_set)
            if c == "character_vagabond":
                bonus = sum(amount for amount, group in SET_MEMBERS
                            if base in group and group.isdisjoint(seen))
                if not bonus and tier == 1 and len(seen) >= 3 and self.wave <= 6:
                    return -1000
                return value + 2*bonus
            # Gladiator gains attack speed per distinct weapon. Fill the
            # first slots quickly but avoid spending a permanent slot on
            # knockback alone or a specialised tool without its scaling.
            if base in ("hand", "torch", "wrench", "screwdriver") and self.wave <= 6:
                return -1000
            if base in ("sword", "circular_saw", "scissors", "jousting_lance"):
                value += 8
            if base in ("ghost_axe", "ghost_flint") and self.wave <= 4:
                value += 6
            return value
        if c == "character_generalist":
            if base in preferred_set:
                return 75 + 7*tier
            return -1000
        if c == "character_king" and tier == 1 and len(self.weapons) >= 3:
            return -1000
        if c == "character_ghost" and base in preferred_set:
            return 70 + 8*tier
        if base in preferred_set and (not self.weapons or base == preferred_set[0]):
            return 85 + 8*tier
        # Allow closely related backups after the early guaranteed offers.
        if base in preferred_set and (self.wave >= 4 or tier >= 2 or self.slots > 6):
            if main_stat(c, (name,)) == main_stat(c, self.weapons) or c == "character_doctor":
                return 51 + 8*tier
        if base in ("chain_gun", "minigun", "nuclear_launcher", "sniper_gun") and (
                main_stat(c, self.weapons) == "ranged_damage" and tier >= 3):
            return 68
        return -1000

    def score(self, choice):
        name = choice.get("id", "")
        if name.startswith("weapon_"):
            return self.weapon_score(choice)
        c, a, w = self.character, self.stats, self.wave
        if c == "character_sick" and a["hp_regeneration"] <= 0:
            # An upgrade from -100 to -96 still gives no passive healing.
            # Only adjust our valuation. Keep the native offer intact.
            if a["hp_regeneration"] + stat_changes(choice)["hp_regeneration"] <= 0:
                choice = dict(choice, effects=[e for e in choice.get("effects", ())
                                               if e.get("key") != "stat_hp_regeneration"])
        if c == "character_renegade":
            # Tier I is zero in the native shop. A *new* common item
            # grants +10 raw damage percentage points. After the 80%
            # reduction those two effective points are worth 10% more
            # DPS at -80%, then only 5% more at -60%. Evaluate both
            # gains and penalties relative to the current multiplier.
            first = name.startswith("item_") and choice.get("tier") == 0 and not self.items[name]
            scale = 20 / max(20, 100 + a["percent_damage"])
            effects = []
            for effect in choice.get("effects", ()):
                amount = effect.get("value")
                if effect.get("key") == "stat_percent_damage" and isinstance(amount, (int, float)):
                    effect = dict(effect, value=amount * scale)
                effects.append(effect)
            if first:
                effects.append(dict(key="stat_percent_damage", value=10 * scale))
            choice = dict(choice, effects=effects)
        if c in ("character_knight", "character_lich"):
            # Offers show unmodified amounts. Lich's +3 ranged upgrade
            # added 1.5, and a -5% penalty actually cost 2.5%. Knight's
            # harvesting penalty also applied at 20% of its printed size.
            scales = ({"stat_harvesting": .2, "stat_attack_speed": .5}
                      if c == "character_knight" else
                      {f"stat_{k}_damage": .5 for k in ("percent", "melee", "ranged", "elemental")})
            effects = []
            for effect in choice.get("effects", ()):
                scale = scales.get(effect.get("key"))
                amount = effect.get("value")
                if (scale and isinstance(amount, (int, float))
                        and (amount > 0 or c == "character_lich" or effect.get("key") == "stat_harvesting")):
                    effect = dict(effect, value=amount * scale)
                effects.append(effect)
            choice = dict(choice, effects=effects)
        if c == "character_wounded":
            # A hit after the last shield is lethal. Healing a larger health
            # bar or reducing damage won't change that. Keep the original
            # offer for the game's purchase and the on-screen recap.
            if name == "item_tardigrade":
                return 105.
            ignored = {"stat_max_hp", "stat_armor", "stat_lifesteal", "stat_hp_regeneration"}
            effects = [e for e in choice.get("effects", ()) if e.get("key") not in ignored]
            reduced = dict(choice, effects=effects)
            value = super().score(reduced, one_hit=True)
            if value < -500:
                return value
            d = stat_changes(reduced)
            value += 2.2 * (min(60, a["dodge"] + d["dodge"]) - min(60, a["dodge"]))
            value += 1.45 * (min(26, a["speed"] + d["speed"]) - min(26, a["speed"]))
            if name in ("item_snail", "item_ugly_tooth"):
                value += 21
            return value
        if c == "character_beast_master" and "pet" in choice.get("tags", ()):
            # No weapon slots. Actual pet offers supply the attacks.
            if name in ("item_catling_gun", "item_bonk_dog", "item_ratzilla",
                        "item_bot_o_mine", "item_blazemander", "item_mosquitor"):
                return 96.
            if name not in ("item_jellyshield", "item_scapegoat"):
                return 32.
        # A self-damage tick triggers Bull's explosion or Masochist's
        # damage bonus. More sources can cost HP without a second trigger.
        triggers = ("item_blood_donation", "item_blood_bag", "item_bloody_hand")
        if c == "character_lich" and name in triggers:
            # A point of missing HP lets a heal trigger Lich's hit even
            # during a clean dodge. Keep two recovery sources and limit
            # this to one item when the guns are already online.
            if (self.hp >= 26 and len(self.weapons) >= 4 and a["hp_regeneration"] >= 10
                    and a["lifesteal"] >= 7 and not any(self.items[i] for i in triggers)):
                return 75.
            return -1000
        if c in ("character_bull", "character_masochist") and name in triggers:
            hp_floor = 20 if c == "character_masochist" else 25
            if (a["hp_regeneration"] >= 14 and self.hp >= hp_floor
                    and not any(self.items.get(i, 0) for i in triggers)):
                return 110. if c == "character_masochist" else 80.
            return -1000
        if c == "character_golem":
            # Golem starts each wave at full health and cannot recover
            # during combat. A healing penalty costs this build nothing.
            choice = dict(choice, effects=[e for e in choice.get("effects", ())
                                           if e.get("key") not in ("stat_hp_regeneration", "stat_lifesteal")])
        if c == "character_chunky":
            # Chunky ignores both signs of ordinary Speed. In particular
            # a Helmet must not trip the generic minimum movement veto.
            choice = dict(choice, effects=[e for e in choice.get("effects", ())
                                           if e.get("key") != "stat_speed" or e.get("stat_scaled")])
        if (c == "character_beast_master" and not self.items.get("item_improved_tools")
                and name != "item_improved_tools"):
            # Pet attacks do not inherit normal attack speed. Keep other
            # effects and any explicit conversions on the original card.
            choice = dict(choice, effects=[e for e in choice.get("effects", ())
                                           if e.get("key") != "stat_attack_speed" or e.get("stat_scaled")])
        value = super().score(choice, cannot_heal=c == "character_golem" or bool(self.items.get("item_torture")))
        if value < -500:
            return value
        if name == "item_ice_cube":
            sources = sum(family(w) in ELEMENTAL_HITS for w in self.weapons)
            if c in ("character_mage", "character_bull") or sources:
                # A secondary source hits fewer targets before the main
                # weapons finish them. Do not sum overlapping procs.
                return max(value, 10. if c in ("character_mage", "character_bull")
                           else 10. * (1 - (1 - sources / len(self.weapons))**3))
            return value
        d = stat_changes(choice)
        stat = main_stat(c, self.weapons)
        ranged = max(6.2, min(15, 153 / max(1, 9 + a["ranged_damage"])))
        if stat != "ranged_damage":
            value -= ranged * d["ranged_damage"]
            current, gain = a[stat], d[stat]
            if c == "character_bull":
                # Bull has no weapon. Each of the three flat damage
                # types contributes the same 3 points to one explosion.
                for key in ("elemental_damage", "ranged_damage"):
                    current += a[key]
                    gain += d[key]
            if c == "character_knight" and stat == "melee_damage":
                # Count the armor bonus on both the existing build and this
                # offer. Two armor adds the same damage as four flat melee.
                current += 2*a["armor"]
                gain += 2*d["armor"]
            if stat == "melee_damage" and self.weapons:
                # Spiky Shields scale directly with armor. Keep ordinary
                # melee and Knight's bonus for the remaining weapons.
                shields = [int(w[-1]) for w in self.weapons if family(w) == "spiky_shield"]
                if shields:
                    n = len(self.weapons)
                    share = 1. - len(shields) / n
                    weight = sum((0., 1., 1.25, 1.5, 2.)[t] for t in shields) / n
                    current = share*current + weight*a["armor"]
                    gain = share*gain + weight*d["armor"]
            if c in ("character_lucky", "character_vampire", "character_cryptid") and stat == "melee_damage":
                # Every additional stick already gives each basic stick
                # four damage. Attack speed then helps the whole set.
                sticks = sum(family(w) == "stick" for w in self.weapons)
                current += 4*max(0, sticks-1)
            value += max(2.3, min(5.4, 128 / max(1, 23 + current))) * gain
            if d["piercing"] or d["bounce"]:
                value -= 55
            if name in {"item_baby_with_a_beard", "item_small_magazine"}:
                value -= 15
            if stat == "melee_damage" and self.weapons:
                # Trading away reach repeatedly left a stick build at
                # -39 range despite its low-risk route around each pack.
                # Favor a small buffer, with diminishing returns after it.
                for cap, weight in ((35, .22), (65, .13)):
                    value += weight * (min(cap, a["range"] + d["range"]) - min(cap, a["range"]))
                # A fist with -69 range couldn't reliably reach an elite
                # from outside its contact zone. Recover the lost reach.
                if any(family(w) in ("fist", "knife", "scissors", "hatchet") for w in self.weapons):
                    value += .30 * (min(0, a["range"] + d["range"]) - min(0, a["range"]))
        if c == "character_generalist":
            other = "melee_damage" if stat == "ranged_damage" else "ranged_damage"
            value += (3 if other == "melee_damage" else 9)*d[other]
        if c == "character_cyborg":
            # Favor effects serving both halves, and price an independent
            # turret especially highly before obtaining the first wrench.
            value += 4*d["ranged_damage"] + .65*d["engineering"]
            if name.startswith("item_turret") or name in ("item_pocket_factory", "item_landmines",
                                                          "item_bot_o_mine"):
                count = sum(family(x) in ("wrench", "screwdriver") for x in self.weapons)
                count += sum(n for key,n in self.items.items() if key.startswith("item_turret"))
                value += 18 + 30/(1+count)
            if name == "item_improved_tools" and a["attack_speed"] > 0:
                value += min(28., .7*a["attack_speed"])
        if c == "character_one_arm":
            # One slot. Leverage the doubled gains on every shotgun pellet
            # while the starting +200 attack speed keeps the reload short.
            value += (.65*ranged*d["ranged_damage"] + .55*d["percent_damage"]
                      + .42*d["crit_chance"] - .32*d["attack_speed"])
        if c in ("character_brawler", "character_ghost", "character_cryptid"):
            value += .85*d["dodge"] if a["dodge"] < 58 else 0
        if c == "character_ghost":
            value -= 6*d["armor"]
            value += 1.25*d["max_hp"]
            if 58 <= a["dodge"] < 90:
                value += 2.2*min(90 - a["dodge"], d["dodge"])
        if c == "character_bull":
            # In wave 17, regenerating at 111 couldn't compensate for
            # 629 px/s pursuers closing on a 531 px/s Bull. After the first
            # chunk of regen, prefer the speed to get out between hits.
            regen = a["hp_regeneration"]
            # Broken Mouth's -1 reduced 22.5 to 21 in the native shop.
            change = 1.5*d["hp_regeneration"]
            early = min(60, regen + change) - min(60, regen)
            value += 3.0*early + 1.3*change + 1.85*d["armor"]
            if w >= 3:
                value += 2.65*(min(42, a["speed"]+d["speed"]) - min(42, a["speed"]))
            value -= 1.18*d["attack_speed"] + 4*d["lifesteal"]
            # Bull's unarmed hit is itself an explosion. Its radius and
            # damage bonuses aren't among the ordinary player stats.
            if name == "item_plastic_explosive":
                value += 44 if self.items[name] < 2 else 22
            if name == "item_dynamite":
                value += 22
            if name == "item_alien_eyes":
                value += 25
            if name == "item_tardigrade":
                value -= 24
            if self.hp < 100:
                value += 1.15*d["max_hp"]
        if c == "character_beast_master":
            value -= ranged * d["ranged_damage"]
            value += 2.1*d["max_hp"] + 1.0*d["luck"] + 1.5*d["hp_regeneration"]
            for pet, key, factor in (("catling_gun", "ranged_damage", 6),
                                     ("bonk_dog", "melee_damage", 3),
                                     ("blazemander", "elemental_damage", 4),
                                     ("bot_o_mine", "engineering", 4)):
                if self.items["item_" + pet]:
                    value += factor*d[key]
        if stat == "engineering" or c in ("character_engineer", "character_technomage"):
            if (name.startswith("item_turret") or name in ("item_pocket_factory", "item_improved_tools",
                                                          "item_landmines", "item_bot_o_mine")
                    or name == "item_tyler" and "structure" in choice.get("tags", ())):
                value += 33
            if stat == "engineering":
                if any(family(x) in ("screwdriver", "plank") for x in self.weapons):
                    value += 1.5*d["melee_damage"] + .11*d["range"]
                    if name == "item_nail":
                        value += 24
                else:
                    value -= 1.0*d["percent_damage"] + .78*d["attack_speed"] + 3.0*d["lifesteal"]
                value += 2*d["hp_regeneration"] + 1.35*d["engineering"]
        if c == "character_pacifist":
            # Surviving enemies supply the end-of-wave reward. Spend on
            # lasting the full minute, especially against the two bosses.
            if name in ("item_silver_bullet", "item_giant_belt", "item_vigilante_ring",
                        "item_wisdom", "item_baby_with_a_beard", "item_power_generator"):
                return 0.
            value -= 5.4*d["melee_damage"] + 1.74*d["percent_damage"]
            value += 1.8*(min(39, a["speed"] + d["speed"]) - min(39, a["speed"]))
            value += 2.2*(min(60, a["dodge"] + d["dodge"]) - min(60, a["dodge"]))
            if name in ("item_snail", "item_ugly_tooth", "item_tardigrade"):
                value += 20
            if name == "item_adrenaline" and a["dodge"] >= 20:
                value += 25
            value += 2*d["armor"] + 1.4*d["max_hp"] + 2*d["hp_regeneration"]
        if c == "character_golem":
            value += 2*d["armor"] + 1.4*d["max_hp"]
            value += 1.1*(min(60, a["dodge"] + d["dodge"]) - min(60, a["dodge"]))
            if name == "item_tardigrade":
                value += 19
        if c in ("character_chunky", "character_glutton", "character_apprentice"):
            value += 1.6*d["max_hp"]
        if c == "character_apprentice" and self.hp < 35:
            # The next level also costs health. Prioritize a buffer before
            # the first elite, even over another small damage bonus.
            value += (5. if self.hp < 14 else 2.5) * d["max_hp"]
        if c == "character_chunky":
            value -= 4.5*d["lifesteal"]
        if c == "character_lich":
            # Wave 17 pursuers reached 626 px/s against 508 at +13%.
            # 95 HP and 12% life steal still ran out in four seconds.
            value += 1.1*d["max_hp"] + 1.6*(min(68, self.hp+d["max_hp"]) - min(68, self.hp))
            value += 2.*(min(14, a["lifesteal"]+d["lifesteal"]) - min(14, a["lifesteal"]))
            if w >= 5:
                value += 1.95*(min(40, a["speed"]+d["speed"]) - min(40, a["speed"]))
            if name == "item_alien_eyes":
                value += min(45., .58*self.hp)
            if name == "item_cute_monkey":
                value += 16
        if c == "character_vampire":
            value += 2.0*d["lifesteal"] + 1.1*d["max_hp"]
        if c == "character_sick":
            # Six automatic guns already trigger frequent heals at the
            # starting 25%. A 46% build at +18 speed lost 70 HP in a
            # cluster of hits from pursuers. Buy room to escape them.
            sustain = min(25, a["lifesteal"] + d["lifesteal"]) - min(25, a["lifesteal"])
            mobility = min(35, a["speed"] + d["speed"]) - min(35, a["speed"])
            value += 2.0*sustain + 1.1*d["max_hp"] + 1.25*mobility
        if c == "character_vampire":
            # Sharp Tooth gains damage directly from life steal. More
            # maximum HP also buys room for the missing-health bonuses.
            teeth = sum(family(x) == "sharp_tooth" for x in self.weapons)
            value += .55*teeth*d["lifesteal"] + .95*d["max_hp"]
            value -= 1.15*d["hp_regeneration"]
        if c in ("character_lucky", "character_cryptid"):
            value += 1.1*d["luck"]
            if name in ("item_cyberball", "item_baby_elephant"):
                value += 37
        if c == "character_lucky":
            # The wave-nine loss came with -35% attack speed and +6%
            # movement. Close the early deficits before the swarm arrives.
            value += 1.05 * (min(0, a["attack_speed"] + d["attack_speed"]) - min(0, a["attack_speed"]))
            value += 1.3 * (min(24, a["speed"] + d["speed"]) - min(24, a["speed"]))
        if c in ("character_farmer", "character_saver", "character_pacifist") and w < 14:
            value += 1.5*d["harvesting"]
        elif w < 13:
            # Early positive harvesting pays out repeatedly, including XP.
            # Price the first points higher when the build has no income
            # yet. Fade before the late shops, where survival takes priority.
            harvest = a["harvesting"]
            gain = min(36, harvest+d["harvesting"]) - min(36, harvest)
            value += min(1.15, (13-w)/7) * gain
        if c == "character_explorer" and a["speed"] < 28:
            value += 1.6*d["speed"]
        if c == "character_speedy":
            # Starts at +30%. Every two additional points grant a point
            # of melee damage and the lance itself scales with speed.
            extra = min(58, a["speed"] + d["speed"]) - min(58, a["speed"])
            value += 1.22*d["speed"] + 1.58*extra
            value += .45*d["speed"] * min(1., sum(family(x) == "jousting_lance"
                                                    for x in self.weapons) / 3)
        if c == "character_masochist":
            # The shotgun build still started wave 11 at -59% damage.
            # Axes earn permanent damage, and structures can help even
            # before a hit. Recover the 4% movement and 5 harvesting of
            # that run before the first elite or horde.
            missing = min(1., max(0., -a["percent_damage"] / 75))
            damage = d["percent_damage"]
            if name == "item_power_generator":
                # stat_changes deliberately excludes scaled effects. Apply
                # the shortage premium to the net change, not just the
                # flat -5 printed below the speed conversion.
                for effect in choice.get("effects", ()):
                    if (effect.get("key") == "stat_percent_damage"
                            and effect.get("stat_scaled") == "stat_speed"
                            and effect.get("nb_stat_scaled") == 1 and effect.get("value") == 1):
                        damage += a["speed"]
                        break
            value += missing * (2.5*damage - 1.4*d["melee_damage"])
            value += 3*d["armor"] + 1.35*d["hp_regeneration"] + .95*d["max_hp"]
            value += 1.35*(min(29, a["speed"] + d["speed"]) - min(29, a["speed"]))
            if w < 11:
                value += 1.7*(min(45, a["harvesting"] + d["harvesting"]) - min(45, a["harvesting"]))
            if name in ("item_turret", "item_turret_flame", "item_turret_laser",
                        "item_turret_rocket", "item_landmines", "item_pocket_factory", "item_bot_o_mine"):
                value += 13 + 31*missing
            if any(self.items.get(i, 0) for i in triggers):
                value += .85*d["dodge"]
            if name in ("item_vigilante_ring", "item_wisdom", "item_power_generator"):
                value += 14 if w < 13 else 6
        if c in ("character_hunter", "character_crazy", "character_jack"):
            value += 1.25*d["crit_chance"] + (.29*d["range"] if c=="character_hunter" else 0.)
        if c == "character_artificer":
            value += 1.5*d["elemental_damage"]
            if name in ("item_dynamite", "item_plastic_explosive", "item_explosive_shells"):
                value += 20
        if (c not in ("character_artificer", "character_bull")
                and name in ("item_dynamite", "item_plastic_explosive", "item_explosive_shells")):
            # Mines share the explosion modifiers even though their base
            # damage scales with engineering, not ordinary percent damage.
            sources = self.items["item_landmines"] + self.items["item_bot_o_mine"]
            sources += sum(family(x) in ("screwdriver", "plank", "shredder", "rocket_launcher",
                                         "nuclear_launcher", "power_fist") for x in self.weapons)
            weight = min(1., sources / 4)
            if name == "item_explosive_shells":
                value += 62 * weight
            elif name == "item_plastic_explosive":
                value += (35 if self.items[name] < 2 else 21) * weight
            else:
                value += 21 * weight
        if c == "character_soldier":
            value += 1.35*d["speed"] if a["speed"] < 22 else 0
        if c == "character_arms_dealer" and name == "item_dangerous_bunny":
            value += 22
        if w >= 4:
            if self.hp < min(77, 13 + 3*w):
                value += .86*d["max_hp"]
                if self.hp < min(45, 9 + 1.9*w):
                    value += 1.1*d["max_hp"]
                # A late charge followed by contact can remove 38 HP in
                # under a second. Take the early HP upgrade in a fragile
                # melee build before spending it on more attack speed.
                if stat == "melee_damage" and self.hp < min(52, 12 + 2.2*w):
                    value += .7*d["max_hp"]
            if a["armor"] < min(12, w - 1) and c != "character_ghost":
                value += 1.55*d["armor"]
                if w >= 8 and a["armor"] < min(6, w - 7):
                    value += 2.5*d["armor"]
        if (w >= 8 and c not in ("character_bull", "character_chunky", "character_old")
                and (stat == "melee_damage" or c == "character_pacifist")):
            value += 1.4*(min(32, a["speed"]+d["speed"]) - min(32, a["speed"]))
        if c not in ("character_bull", "character_pacifist") and a["attack_speed"] < 45:
            value += .51*d["attack_speed"]
        if name in {"item_ugly_tooth", "item_snail"} or name == "item_cute_monkey" and c != "character_golem":
            value += 7
        return value

    def buy_priority(self, choice, cash):
        value = self.score(choice)
        price = choice.get("price", -1)
        if value <= 0 or price < 0:
            return 0.
        if family(choice.get("id", "")):
            return value + 20
        if self.character == "character_arms_dealer" and len(self.weapons) < 3 and cash-price < 30+8*self.wave:
            return 0.
        if len(self.weapons) < self.slots and self.wave <= 5 and value < 15:
            return 0.
        cost = price / (1 + .13*self.wave)
        if self.wave < 19 and value < .2*cost:
            return 0.
        if self.character in ("character_saver", "character_streamer") and self.wave < 16:
            target = min(800, max(0, (self.wave-3)*65))
            if self.character == "character_streamer":
                target = min(target, self.streamer_reserve_cap)
            if cash-price < target and value < 18:
                return 0.
        return value/(1+cost/43)
