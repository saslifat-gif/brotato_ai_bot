"""Generate offers and encounters from completed runs, independent of logged decisions."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from math import floor
import numpy as np

from brotato_ai.ui import build_guides
from brotato_ai.ui.roster import RosterBuild
from brotato_ai.ui.smg_survival import reroll_fee, stat_changes
from tools.launch.streamer_campaign import Build, KINDS, duration, sim
from tools.launch.streamer_arena import arrival_rate
from tools.launch.streamer_shop import RUNS
from v4.d5_menu import D5Menu
from v4.live_storage import has_log, open_log
from v4.streamer_shop import CHAR, STRUCTURES


def events(match, name):
    with open_log(match/(name+'.jsonl')) as f:
        yield from map(json.loads, f)


# Slot numbers index reinforcements[wave] in native/streamer_roster.h.
# A missing type means a draw from the corresponding wave mix.
SPAWN_SLOTS = {
    1:'baby_alien', 2:'baby_alien chaser', 3:'baby_alien chaser charger fly',
    4:'baby_alien spitter helmet_alien fly', 5:'baby_alien chaser charger spitter',
    6:'baby_alien chaser charger fly', 7:'baby_alien charger spitter slasher',
    8:'baby_alien spitter bruiser horned_bruiser', 9:'chaser fin_alien charger bruiser',
    10:'baby_alien chaser charger bruiser helmet_alien',
    11:'baby_alien fly charger pursuer spitter chaser',
    12:'baby_alien chaser charger pursuer bruiser fin_alien',
    13:'helmet_alien baby_alien fly spitter bruiser',
    14:'helmet_alien baby_alien junkie chaser bruiser',
}


def arrivals(match, records, hordes, bosses, timed, binned):
    """Retain arrival times only. Never import the player's kills, movement or build."""
    clocks, streams = {}, defaultdict(list)
    if has_log(match/'combat-links.jsonl'):
        for r in events(match,'combat-links'):
            wave = r['wave']
            if r['kind'] == 'player':
                clocks[wave] = r['frame']
            elif (r['kind'] == 'spawn' and wave in clocks and r['name'] not in KINDS
                    and not r['name'].endswith('tree.tscn')):
                streams[wave].append((r['frame']-clocks[wave],r['name']))
    for wave, samples in records.items():
        length = duration(wave)
        ticks = length*sim.HZ
        horde = wave in hordes
        key = wave, horde
        if samples[-1][0] > 1.6 or samples[-1][1] <= 0:
            continue
        # Older captures expose a cumulative roster counter about once a
        # second. Reconstruct groups with a 3-physics-frame release interval.
        table = np.zeros((ticks,2),np.float32)
        table[:,1] = -1
        prev = 0
        for left, count in samples:
            count = max(prev,count-(len(bosses.get(wave,{})) if length-left>=1.5 else 0))
            if count > prev:
                start = max(1,round(length-left))
                first = min(ticks-1,round((start-.08)*sim.HZ))
                for i in range(count-prev):
                    table[min(ticks-1,first+round(i*.05*sim.HZ)),0] += 1
            prev = count
        binned[key].append(table)
        if not (.9*prev <= len(streams[wave]) <= 1.1*prev):
            continue
        exact = np.zeros_like(table)
        exact[:,1] = -1
        slots = {k:i for i,k in enumerate(SPAWN_SLOTS.get(wave,'').split())}
        for frame, name in streams[wave]:
            tick = round(frame*sim.HZ/60)
            if 0<=tick<ticks:
                exact[tick,0] += 1
                exact[tick,1] = slots.get(name,-1)
        timed[key].append(exact)


class Catalog:
    """Shop prices, rarity mix, and elite sightings are conditioned on wave."""
    def __init__(self, names):
        self.offers = defaultdict(list)
        self.upgrades = defaultdict(list)
        self.crates = defaultdict(list)
        self.schedules = []
        self.bosses = defaultdict(list)
        self.timed, self.binned = defaultdict(list), defaultdict(list)
        for name in names:
            m = RUNS/name/'match-001'
            schedule = next(events(m, 'encounters'))
            self.schedules.append((tuple(schedule['elite_waves']), tuple(schedule['hordes'])))
            seen = defaultdict(dict)
            records = defaultdict(list)
            for row in events(m, 'combat'):
                records[row['wave']].append((row['left'],row.get('observed_arrivals') or 0))
                for e in row.get('elites', ()):
                    if e['id'] in KINDS:
                        seen[row['wave']].setdefault(e['id'], (e['max_hp'], e['distance']))
            for w, bosses in seen.items():
                if len(bosses) == (2 if w == 20 else 1):
                    self.bosses[w].append(bosses)
            arrivals(m, records, schedule['hordes'], seen, self.timed, self.binned)
            pages = set()
            for row in events(m, 'shop'):
                w = row['wave']['number']
                phase = row['phase']
                button = {'shop':'BuyButton', 'upgrade':'ChooseButton', 'item_found':'TakeButton'}.get(phase)
                if not button or w > 19:
                    continue
                page = tuple(a['choice'] for a in row['actions'] if a['name'] == button and a.get('choice'))
                key = w, phase, tuple(c['id'] for c in page)
                if key in pages:
                    continue
                pages.add(key)
                # A partial screen would condition offers on previous purchases.
                if phase == 'shop' and len(page) == 4:
                    self.offers[w].append(page)
                elif phase == 'upgrade' and len(page) == 4:
                    self.upgrades[w].append(page)
                elif phase == 'item_found' and page:
                    self.crates[w].append(page[0])
        if any(not pool[w] for pool in (self.offers, self.upgrades, self.crates) for w in range(1,20)):
            raise ValueError('Missing wave-specific cards')
        if not self.bosses[20] or any(not self.bosses[w] for waves, _ in self.schedules for w in waves):
            raise ValueError('Missing recorded elite encounter')

    def route(self, rng):
        waves, hordes = rng.choice(self.schedules)
        return {w:rng.choice(self.bosses[w]) for w in (*waves,20)}, hordes

    def spawns(self, wave, horde, rng):
        key = wave, horde
        templates = self.timed.get(key) or self.binned.get(key)
        if templates:
            return rng.choice(templates)
        # Sparse schedules, including the unseen end of the last wave.
        length = duration(wave)
        table = np.empty((length*sim.HZ,2),np.float32)
        table[:,1] = -1
        for t in range(0,length,10):
            r = arrival_rate(wave,horde,length-t,min(10,length-t))
            table[t*sim.HZ:(t+10)*sim.HZ,0] = r/sim.HZ
        return table

    def shop(self, w, rng, locked):
        # Use the visible mix of weapon and item slots as a template, then
        # draw fresh, unlocked cards from other screens at the same wave.
        pages = self.offers[w]
        cards = list(locked)
        for original in rng.choice(pages)[len(cards):]:
            weapon = original['id'].startswith('weapon_')
            for _ in range(16):
                c = rng.choice(rng.choice(pages))
                if (c['id'].startswith('weapon_') == weapon and not c.get('locked')
                        and all(x['id'] != c['id'] for x in cards)):
                    cards.append(c)
                    break
            else:
                cards.append(original)
        return cards


EXTRA = {'remove_speed','xp_gain','trees','consumable_heal','number_of_enemies','items_price',
         'free_rerolls','item_box_gold','gain_pct_gold_start_wave','one_shot_trees',
         'heal_when_pickup_gold','heal_on_crit_kill','chance_double_gold','enemy_fruit_drops'}


@dataclass
class Loadout(Build):
    level: int = 0  # completed level gains, starting at zero
    xp: float = 0.
    items: Counter = field(default_factory=Counter)
    locked: list = field(default_factory=list)
    rerolls: int = 0
    buys: int = 0
    upgrades: int = 0

    def attributes(self):
        s = self.stats
        return (self.level, self.xp, s['xp_gain'], s['crit_chance'], s['luck'],
                s['consumable_heal'], s['trees'], s['damage_turrets'], s['engineering'],
                self.items['item_garden'], s['one_shot_trees'], s['heal_when_pickup_gold'],
                s['heal_on_crit_kill'], s['chance_double_gold'], s['enemy_fruit_drops'],
                s['piercing_damage'])

    def earn(self, result, details):
        self.cash += int(result[7])
        self.bank = int(result[19])
        prior = self.level
        self.level, self.xp = int(details[0]), float(details[1])
        # Passive material generation never counts toward XP. The native
        # simulation has already credited actual pickups during combat.
        harvest = self.harvest()
        self.xp += max(0, harvest)*max(0, 1+self.stats['xp_gain']/100)
        while self.xp >= (self.level+4)**2:
            self.xp -= (self.level+4)**2
            self.level += 1
        self.stats['max_hp'] += self.level-prior
        self.cash += int(details[2])*self.stats['item_box_gold']
        return self.level-prior

    def apply(self, card):
        name = card['id']
        if name.startswith('item_'):
            self.items[name] += 1
        self.stats.update(stat_changes(card))
        for e in card['effects']:
            if e['key'] in EXTRA and not e.get('custom_key') and not e.get('stat_scaled'):
                self.stats[e['key']] += e['value']
        if name in STRUCTURES:
            self.stats['armor'] += 2
        if name == 'item_turret_healing':
            self.stats['healing_turrets'] += 1
        elif name.startswith('item_turret'):
            self.stats['damage_turrets'] += 1
        self.stats['max_hp'] = max(1, self.stats['max_hp'])

    def promote(self, tier):
        if self.add_weapon(tier):
            return True
        # Full and no direct merge. Combine a legal pair to open a slot.
        pair = next((k for k in range(1,4) if self.weapons.count(k) >= 2), None)
        if pair is None:
            return False
        self.weapons.remove(pair)
        self.weapons.remove(pair)
        self.weapons.extend((pair+1, tier))
        return True

    def view(self, w, menu):
        weapons = [dict(id=f'weapon_slingshot_{tier}') for tier in self.weapons]
        b = RosterBuild.from_state(CHAR, w, self.stats.copy(), self.items.copy(),
                                   self.stats['max_hp'], dict(weapons=weapons))
        if len(weapons) >= 4:
            b.streamer_reserve_cap = menu.shop_reserve_cap
            if len(weapons) == 6 and 5 <= w <= 7 and menu.shop_weights.reserve:
                b.streamer_reserve_cap = menu.shop_weights.reserve
        menu.stats, menu.hp = b.stats, b.hp
        return b

    def intermission(self, w, catalog, menu, rng, levels, crates):
        menu.shop_wallets[w] = self.cash
        menu._shop_rerolls = 0
        for _ in range(crates):
            c = rng.choice(catalog.crates[w])
            if menu.rate_trade(self.view(w, menu), c) >= (1.5 if w == 19 else 3):
                self.apply(c)
            else:
                refund = floor(c['base_value']*.25)
                self.cash += refund
                self.recycled += refund
        for _ in range(levels):
            build = self.view(w, menu)
            page = rng.choice(catalog.upgrades[w])
            self.apply(max(page, key=lambda card: menu.rate_trade(build, card)))
            self.upgrades += 1
        paid = 0
        free = self.stats['free_rerolls']
        locked, self.locked = self.locked, []
        for roll in range(9):
            page = catalog.shop(w, rng, locked)
            locked = []
            # Reserve a matching weapon when this wave cannot pay for it.
            for c in page:
                if not c['id'].startswith('weapon_slingshot_'):
                    continue
                price = self.price(c)
                if price <= self.cash and self.promote(1+c['tier']):
                    self.buy(price)
                elif price > self.cash and len(locked) < 2 and w < 19:
                    locked.append(c)
            items = [c for c in page if c['id'].startswith('item_')]
            while items and not (locked and len(self.weapons)<6):
                b = self.view(w, menu)
                reserve = min(build_guides.reserve(b), b.streamer_reserve_cap)
                best, index = 0., None
                for i, raw in enumerate(items):
                    price = self.price(raw)
                    if price > self.cash-reserve:
                        continue
                    c = dict(raw, price=price, affordable=True, locked=False)
                    if build_guides.starter_budget(b, c, self.cash, roll):
                        continue
                    value = menu.rate_trade(b, c, self.cash)
                    if value > best:
                        best, index = value, i
                if index is None:
                    break
                c = items.pop(index)
                self.buy(self.price(c))
                self.apply(c)
            fee = reroll_fee(w, paid, free, self.stats['reroll_price_reduction'])
            b = self.view(w, menu)
            reserve = min(build_guides.reserve(b), b.streamer_reserve_cap)
            budget = max(reserve, 9+2*w if len(self.weapons)<6 else 15+4*w)
            if w == 19:
                budget = 38
            if roll == 8 or (fee and (locked or self.cash < fee+budget)):
                break
            self.cash -= fee
            self.paid += fee
            self.rerolls += 1
            menu._shop_rerolls += 1
            if free:
                free -= 1
            else:
                paid += 1
        self.locked = locked
        self.cash += floor(self.cash*self.stats['gain_pct_gold_start_wave']/100)

    def price(self, card):
        return max(1, floor(card['price']*max(.1, 1+self.stats['items_price']/100)))

    def buy(self, price):
        self.cash -= price
        self.paid += price
        self.buys += 1


def shop_policy(out, weights, cap):
    menu = D5Menu(None, out, character=CHAR, difficulty=5, new_profile=True)
    menu.shop_weights, menu.shop_reserve_cap = weights, cap
    return menu
