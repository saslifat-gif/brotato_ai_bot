"""Character preferences for the live Crash Zone roster.

A preference list breaks ties between offers on the current save. Only a
visible native weapon cell can be chosen, including on a second pick.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from brotato_ai.ui.smg_survival import Build, stat_changes

GUNS = "smg double_barrel_shotgun slingshot revolver shredder pistol"
STICKS = "stick spear fighting_stick ghost_axe hatchet fist scissors"
SPELLS = "taser icicle lightning_shiv wand torch flamethrower fireball"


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
    "lucky": gun("slingshot smg double_barrel_shotgun revolver"),
    "mutant": gun(),
    "generalist": gun("smg double_barrel_shotgun spear stick ghost_axe slingshot"),
    "loud": gun(),
    "multitasker": melee(STICKS, 12),
    "wildling": melee(),
    "pacifist": melee("hand taser fist spiky_shield"),
    "gladiator": melee("spear ghost_axe sword stick scissors hatchet shield fist chopper"),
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
    "cyborg": gun("smg double_barrel_shotgun wrench screwdriver"),
    "glutton": melee("pruner chopper spear stick"),
    "jack": gun("laser_gun revolver smg double_barrel_shotgun"),
    "lich": gun("smg slingshot medical_gun double_barrel_shotgun"),
    "apprentice": gun(),
    "cryptid": melee("stick spear ghost_axe hand"),
    "fisherman": melee("spear stick ghost_axe"),
    "golem": melee("spiky_shield rock spear stick fist"),
    "king": gun(),
    "renegade": gun("smg double_barrel_shotgun shredder revolver"),
    "one_arm": gun("slingshot smg double_barrel_shotgun shredder", 1),
    "bull": melee("", 0),
    "soldier": gun(),
    "masochist": melee("spiky_shield scissors spear stick"),
    "knight": melee("sword spear spiky_shield ghost_axe scissors"),
    "baby": gun(GUNS, 24),
    "vagabond": melee(),
    "technomage": spell(),
    "vampire": melee("scissors spear stick ghost_axe"),
    "beast_master": gun(),
    "wounded": gun(),
}.items()}

WEAPON_ID = re.compile(r"weapon_([a-z0-9_]+)_([1-4])")
RANGED = frozenset((GUNS + " medical_gun crossbow laser_gun rail_gun taser icicle wand "
                    "fireball flamethrower rocket_launcher nuclear_launcher ghost_scepter "
                    "chain_gun minigun sniper_gun potato_thrower obliterator").split())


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
    if character == "character_bull":
        return "melee_damage"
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

    @classmethod
    def from_state(cls, character, wave, stats, items, hp, build):
        names = tuple(w["id"] for w in build.get("weapons", ()))
        tiers = tuple(int(w[-1]) for w in names if family(w))
        slots = PROFILES[character].slots
        if character == "character_baby":
            slots = max(len(names), min(slots, max(1, stats.get("level", wave+1))))
        return cls(wave, tiers, stats, items, hp, character, names, slots)

    def weapon_score(self, choice):
        name = choice["id"]
        base = family(name)
        if not base or self.slots == 0:
            return -1000
        c = self.character
        tier = int(name[-1])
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
        if merge and (len(self.weapons) >= self.slots or different or
                      c == "character_generalist" and count >= 3):
            return (0, 16, 23, 32)[tier] + (3 if self.wave < 10 else 0)
        if seen[base]:
            return 98 + 8*tier
        plan = PROFILES[c]
        preferred_set = plan.families
        if different:
            return 68 + 9*tier + 7*int(base in preferred_set)
        if c == "character_generalist":
            if base in preferred_set:
                return 75 + 7*tier
            return -1000
        if c == "character_king" and tier == 1 and len(self.weapons) >= 3:
            return -1000
        if c in ("character_ghost", "character_cyborg") and base in preferred_set:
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
        # A self-damage tick triggers Bull's explosion. Require enough
        # regeneration and a health buffer before taking a single source.
        triggers = ("item_blood_donation", "item_blood_bag")
        if c == "character_bull" and name in triggers:
            if (a["hp_regeneration"] >= 14 and self.hp >= 25
                    and not any(self.items.get(i, 0) for i in triggers)):
                return 80.
            return -1000
        value = super().score(choice)
        if value < -500:
            return value
        d = stat_changes(choice)
        stat = main_stat(c, self.weapons)
        ranged = max(6.2, min(15, 153 / max(1, 9 + a["ranged_damage"])))
        if stat != "ranged_damage":
            value -= ranged * d["ranged_damage"]
            value += max(2.3, min(5.4, 128 / max(1, 23 + a[stat]))) * d[stat]
            if d["piercing"] or d["bounce"]:
                value -= 55
            if name in {"item_baby_with_a_beard", "item_small_magazine"}:
                value -= 15
            if stat == "melee_damage" and a["range"] < 65:
                value += .13*d["range"]
        if c == "character_generalist":
            other = "melee_damage" if stat == "ranged_damage" else "ranged_damage"
            value += (3 if other == "melee_damage" else 9)*d[other]
        if c == "character_cyborg":
            value += 4*d["ranged_damage"]
        if c in ("character_brawler", "character_ghost", "character_masochist", "character_cryptid"):
            value += .85*d["dodge"] if a["dodge"] < 58 else 0
        if c == "character_ghost":
            value -= 6*d["armor"]
            value += 1.25*d["max_hp"]
            if 58 <= a["dodge"] < 90:
                value += 2.2*min(90 - a["dodge"], d["dodge"])
        if c == "character_bull":
            value += 4.3*d["hp_regeneration"] + 1.85*d["armor"]
            value -= 1.18*d["attack_speed"] + 4*d["lifesteal"]
            value += 3*(d["elemental_damage"] + d["ranged_damage"])
        if c in ("character_engineer", "character_streamer", "character_technomage"):
            if name.startswith("item_turret") or name in ("item_pocket_factory", "item_improved_tools",
                                                          "item_landmines", "item_bot_o_mine"):
                value += 33
            if stat == "engineering":
                value -= 1.0*d["percent_damage"] + .78*d["attack_speed"] + 3.0*d["lifesteal"]
                value += 2*d["hp_regeneration"] + 1.35*d["engineering"]
        if c == "character_pacifist":
            value -= 5*d["melee_damage"] + 1.42*d["percent_damage"]
            value += 1.8*d["speed"] if a["speed"] < 27 else 0
            value += 2*d["armor"] + 1.4*d["max_hp"] + 2*d["hp_regeneration"]
        if c == "character_golem":
            value -= 4.8*d["lifesteal"] + 1.2*d["hp_regeneration"]
            value += 2*d["armor"] + 1.4*d["max_hp"]
        if c in ("character_chunky", "character_glutton", "character_lich", "character_apprentice"):
            value += 1.6*d["max_hp"]
        if c == "character_chunky":
            value -= 4.5*d["lifesteal"] + 3.1*d["speed"]
        if c in ("character_sick", "character_lich", "character_vampire", "character_wounded"):
            value += 2.0*d["lifesteal"] + 1.1*d["max_hp"]
        if c in ("character_lucky", "character_cryptid"):
            value += 1.1*d["luck"]
            if name in ("item_cyberball", "item_baby_elephant"):
                value += 37
        if c in ("character_farmer", "character_saver", "character_pacifist") and w < 14:
            value += 1.5*d["harvesting"]
        if c in ("character_speedy", "character_explorer") and a["speed"] < 28:
            value += 1.6*d["speed"]
        if c in ("character_knight", "character_masochist"):
            value += 3*d["armor"]
        if c in ("character_hunter", "character_crazy", "character_jack"):
            value += 1.25*d["crit_chance"] + (.29*d["range"] if c=="character_hunter" else 0.)
        if c == "character_artificer":
            value += 1.5*d["elemental_damage"]
            if name in ("item_dynamite", "item_plastic_explosive", "item_explosive_shells"):
                value += 20
        if c == "character_soldier":
            value += 1.35*d["speed"] if a["speed"] < 22 else 0
        if c == "character_arms_dealer" and name == "item_dangerous_bunny":
            value += 22
        if w >= 4:
            if self.hp < min(77, 13 + 3*w):
                value += .86*d["max_hp"]
                # A late charge followed by contact can remove 38 HP in
                # under a second. Take the early HP upgrade in a fragile
                # melee build before spending it on more attack speed.
                if stat == "melee_damage" and self.hp < min(52, 12 + 2.2*w):
                    value += .7*d["max_hp"]
            if a["armor"] < min(12, w - 1) and c != "character_ghost":
                value += 1.55*d["armor"]
        if c not in ("character_bull", "character_pacifist") and a["attack_speed"] < 45:
            value += .51*d["attack_speed"]
        if name in {"item_ugly_tooth", "item_snail", "item_cute_monkey"}:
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
            if cash-price < min(800, max(0, (self.wave-3)*65)) and value < 18:
                return 0.
        return value/(1+cost/43)
