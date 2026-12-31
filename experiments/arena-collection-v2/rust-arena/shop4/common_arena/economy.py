"""Persistent campaign build and seeded menus from training-only offer observations."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import ceil
from random import Random
import json
from brotato_ai.ui.smg_survival import reroll_fee
from .records import TRAIN, training_folder

# Tier indices match shop telemetry, starting at zero.
WEAPONS = {
    "weapon_smg": ((3,4,5,8), (.5,.6,.7,.8), (4,4,4,3), 400),
    "weapon_slingshot": ((10,13,16,20), (.8,.8,.8,.8), (55,52,50,48), 300),
    "weapon_double_barrel_shotgun": ((3,6,9,9), (.8,.85,.9,1), (82,77,72,72), 350),
}
STATS = ("max_hp","armor","dodge","speed","hp_regeneration","lifesteal","ranged_damage",
         "percent_damage","attack_speed","range","crit_chance","harvesting","luck",
         "pickup_range","xp_gain","items_price","free_rerolls","reroll_price_reduction",
         "number_of_enemies","melee_damage","elemental_damage","engineering",
         "explosion_damage","hp_start_next_wave","recycling_gains")
# Loud SMG: four cards, reroll, leave/recycle, four toggles, six merges, six sales.
ACTIONS = 22
SMG_BASE = (20, 39, 74, 149)
SPECIAL_EFFECTS = {'hp_cap', 'torture', 'lose_hp_per_second'}
CHARACTERS = ("character_well_rounded","character_loud","character_apprentice","character_bull")


def price(base, wave, modifier=0):
    return max(1, ((10+wave)*base+10*wave)*max(10,100+modifier)//1000)


def weapon_allowed(inventory, limit, name, tier):
    return len(inventory)<limit or (tier<3 and (name,tier) in inventory)


def effects(card):
    out = Counter()
    for e in card["effects"]:
        key = e["key"].removeprefix("stat_")
        if (e.get("custom_key") or e.get("stat_scaled") or (key not in STATS and key not in SPECIAL_EFFECTS)
                or not isinstance(e.get("value"),(int,float))):
            return None
        out[key] += e["value"]
    return out


@lru_cache(maxsize=1)
def catalog():
    """Only card attributes. No saved actions, scores, balances or policy decisions."""
    pool = defaultdict(list)
    for match in TRAIN:
        with (training_folder(match)[0]/"shop.jsonl").open("rb") as stream:
            last = None
            for line in stream:
                row = json.loads(line)
                phase,w = row["phase"],row["wave"]["number"]
                cards = []
                for a in row["actions"]:
                    if a["name"] not in ("ChooseButton","TakeButton","BuyButton"):
                        continue
                    c = a.get("choice")
                    if not c or c.get("locked"):
                        continue
                    weapon = c["category"]=="weapon"
                    delta = Counter() if weapon else effects(c)
                    if (weapon and c["base_id"] not in WEAPONS) or (not weapon and not delta):
                        continue
                    cards.append(dict(id=c["id"],kind=c["category"],base=c["base_value"],
                                      weapon=c["base_id"] if weapon else "",tier=c["tier"],
                                      delta=delta))
                ids = {c["id"] for c in cards}
                if ids and not (last and last[:2]==(phase,w) and ids <= last[2]):
                    pool[phase].extend((w,c) for c in cards)
                last = phase,w,ids
    # Missing from the training menus. Add one copy per late shop window;
    # this is a synthetic offer frequency, not a measured drop rate.
    if not any(c['id']=='item_torture' for _,c in pool['shop']):
        for wave in range(8,20):
            pool['shop'].append((wave,dict(id='item_torture',kind='item',base=100,
                weapon='',tier=3,delta=Counter(max_hp=15,torture=5))))
    return pool


class Build:
    def __init__(self, match):
        if match not in TRAIN:
            raise ValueError("Campaign requires a designated training opening")
        path,meta = training_folder(match)
        opening = json.loads((path/"opening.json").read_bytes())
        raw = opening["difficulty_build"]
        self.character = raw["character_id"]
        if self.character not in CHARACTERS:
            raise ValueError("Unsupported starting character")
        self.danger = meta["danger"]
        self.stats = Counter({k.removeprefix("stat_"):v for k,v in raw["stats"].items()})
        self.cash = int(opening["counters"]["materials"])
        self.weapons = [(c["base_id"],c["tier"]) for c in raw["weapons"]]
        if any(k not in WEAPONS for k,t in self.weapons):
            raise ValueError("Unsupported starting weapon")
        self.limit = 0 if self.character=="character_bull" else 6
        self.items = Counter()
        self.periodic,self.per_level = Counter(),Counter()
        for c in raw["items"]:
            for e in c["effects"]:
                key = e["key"].removeprefix("stat_")
                if e.get("custom_key")=="stats_end_of_wave":
                    self.periodic[key] += e["value"]
                elif e.get("custom_key")=="stats_on_level_up":
                    self.per_level[key] += e["value"]
                elif key=="number_of_enemies":
                    self.stats[key] = e["value"]
        self.level,self.xp,self.bank = 0,0.,0
        self.held = []
        self.hp_cap = raw.get("hp_cap") or 99999999

    @property
    def hp(self):
        return max(1,min(self.hp_cap,self.stats["max_hp"]))

    def experience(self,amount):
        self.xp += max(0,amount)*max(0,1+self.stats["xp_gain"]/100)
        while self.xp >= (self.level+4)**2:
            self.xp -= (self.level+4)**2
            self.level += 1
            self.stats["max_hp"] += 1
            self.stats.update(self.per_level)

    def harvest(self):
        value = self.stats["harvesting"]
        self.cash = max(0,self.cash+value)
        self.experience(value)
        self.stats["harvesting"] += ceil(.05*max(0,value))
        self.stats.update(self.periodic)
        return value

    def legal_offer(self,c):
        return bool(c['weapon']) or self.legal(c)

    def legal(self,c):
        if not c["weapon"]:
            return c['id'] not in ('item_handcuffs','item_torture') or not self.items[c['id']]
        return weapon_allowed(self.weapons,self.limit,c["weapon"],c["tier"])

    def grant(self,c):
        if not self.legal(c):
            raise ValueError("Weapon cannot fit or merge")
        if c["weapon"]:
            pair = c["weapon"],c["tier"]
            if len(self.weapons)<self.limit:
                self.weapons.append(pair)
            else:
                self.weapons[self.weapons.index(pair)] = pair[0],pair[1]+1
        else:
            if 'hp_cap' in c['delta']:
                self.hp_cap = min(self.hp_cap, c['delta']['hp_cap'] or self.hp)
            self.stats.update(c["delta"])
            if c["kind"]=="item":
                self.items[c["id"]] += 1

    def refund(self, i, wave):
        # Same recycling convention as crate items; no discount arbitrage.
        family,tier = self.weapons[i]
        if family != 'weapon_smg':
            raise ValueError('Loud SMG only')
        return price(SMG_BASE[tier],wave,0)*max(0,25+self.stats['recycling_gains'])//100

    def combine(self,i):
        k,t = self.weapons[i]
        if t>=3 or self.weapons.count((k,t))<2:
            raise ValueError("No matching pair")
        self.weapons[i] = k,t+1
        self.weapons.remove((k,t))

    def effective(self):
        s = self.stats.copy()
        primitive = sum(k=="weapon_slingshot" for k,_ in self.weapons)
        s["max_hp"] += max(0,primitive-1)*3
        s["range"] += max(0,len(self.weapons)-primitive-1)*10
        s["max_hp"] = max(1,min(s["max_hp"],self.hp_cap))
        return s

    def guns(self):
        return self.gun_stats(self.weapons,self.effective())

    @staticmethod
    def gun_stats(weapons,s):
        """Project equipped tiers and effective stats into next-wave weapon fields."""
        guns = []
        for k,t in weapons:
            base,coeff,period,reach = WEAPONS[k]
            # The scaled flat bonus truncates before applying percent damage.
            raw = base[t]+int(coeff[t]*s["ranged_damage"])
            damage = (raw*(100+s["percent_damage"])+50)//100
            rate = s["attack_speed"]
            frames = period[t]*100//(100+rate) if rate>=0 else period[t]*(100-rate)//100
            frames = max(2,frames)
            guns.append(dict(id=k, tier=t, attack_type=k,damage=max(1,damage),
                range=max(25,reach+s["range"]),cooldown_duration=frames,cooldown_frames=frames,
                cooldown_seconds=0.,cooldown_remaining=0.,ready=True,ammo=-1,ammo_capacity=-1,
                crit_chance=max(0,min(1,(1 if k=="weapon_smg" else 3)/100+s["crit_chance"]/100)),
                crit_damage=1.5 if k=="weapon_smg" else 2.,projectiles=4 if "shotgun" in k else 1))
        return guns


class Market:
    """0–3 choose, 4 reroll, 5 leave/recycle, 6–9 toggle, 10–15 combine, 16–21 sell."""
    def __init__(self,build,wave,seed,levels,crates=0):
        self.build,self.wave,self.seed = build,wave,seed
        self.levels,self.crates = levels,crates
        self.paid,self.free = 0,0
        self.events = []
        self.pages = Counter()
        self.next_page()

    def next_page(self):
        self.phase = "item_found" if self.crates else "upgrade" if self.levels else "shop"
        self.cards = []
        if self.phase=="shop":
            self.paid = 0
            self.free = self.build.stats["free_rerolls"]
            self.cards,self.build.held = self.build.held,[]
        self.fill()

    def fill(self):
        rng = Random(f"{self.seed}/offers/{self.wave}/{self.phase}/{self.pages[self.phase]}")
        self.pages[self.phase] += 1
        pool = catalog()[self.phase]
        nearest = min(abs(n-self.wave) for n,c in pool)
        choices = [c for n,c in pool if abs(n-self.wave)<=max(1,nearest)
                   and c['weapon'] in ('','weapon_smg') and self.build.legal_offer(c)]
        rng.shuffle(choices)
        ids = {c["id"] for c in self.cards}
        for card in choices:
            if len(self.cards) >= (1 if self.phase=="item_found" else 4):
                break
            if card["id"] not in ids:
                self.cards.append(dict(card,locked=False,offer_wave=self.wave))
                ids.add(card["id"])
        if not self.cards:
            raise ValueError("No supported cards in pool")

    @property
    def fee(self):
        return reroll_fee(self.wave,self.paid,self.free,self.build.stats["reroll_price_reduction"])

    def cost(self,c):
        return price(c["base"],c["offer_wave"],self.build.stats["items_price"]) if self.phase=="shop" else 0

    def mask(self):
        mask = [False]*ACTIONS
        b = self.build
        if self.phase=="done":
            return mask
        for i,c in enumerate(self.cards):
            if c:
                mask[i] = b.cash>=self.cost(c) and b.legal(c)
                mask[i+6] = self.phase=="shop"
        mask[4] = (self.phase!="item_found" and self.fee<=b.cash
                   and sum(bool(c and c["locked"]) for c in self.cards)<4)
        mask[5] = self.phase!="upgrade"
        if self.phase=="shop":
            for i,pair in enumerate(b.weapons):
                mask[10+i] = pair[1]<3 and b.weapons.count(pair)>1
                mask[16+i] = pair[0]=='weapon_smg'
        return mask

    def act(self,i):
        if not 0<=i<ACTIONS or not self.mask()[i]:
            raise ValueError("Illegal menu action")
        b = self.build
        phase,before = self.phase,b.cash
        c = self.cards[i] if i<4 else self.cards[i-6] if 6<=i<10 else None
        if i<4:
            b.cash -= self.cost(c)
            b.grant(c)
            if phase=="shop":
                role = "buy"
                self.free += c["delta"]["free_rerolls"]
                self.cards[i] = None
            else:
                role = "upgrade" if phase=="upgrade" else "take"
                self.crates -= int(phase=="item_found")
                self.levels -= int(phase=="upgrade")
                self.next_page()
        elif i==4:
            role = "reroll"
            b.cash -= self.fee
            if self.free:
                self.free -= 1
            else:
                self.paid += 1
            self.cards = [a for a in self.cards if a and a["locked"]]
            self.fill()
        elif i==5 and phase=="item_found":
            role,c = "recycle",self.cards[0]
            b.cash += price(c["base"],self.wave,b.stats["items_price"])*max(0,25+b.stats["recycling_gains"])//100
            self.crates -= 1
            self.next_page()
        elif i==5:
            role = "next_wave"
            b.held = [a for a in self.cards if a and a["locked"]]
            self.phase = "done"
        elif i<10:
            role = 'unlock' if c['locked'] else 'lock'
            c['locked'] = not c['locked']
        elif i<16:
            role = "combine"
            b.combine(i-10)
        else:
            role = 'sell'
            b.cash += b.refund(i-16,self.wave)
            b.weapons.pop(i-16)
        self.events.append(dict(wave=self.wave,phase=phase,role=role,action=i,
                                card=c and c["id"],cost=before-b.cash,cash=b.cash))
