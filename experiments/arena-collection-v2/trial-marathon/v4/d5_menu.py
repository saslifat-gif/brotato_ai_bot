"""Native UI only. Do not accept a retry, restore a save, or buy via BanButton."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from brotato_ai.domain.bull import seek_upgrade as seek_bull_upgrade
from brotato_ai.domain.streamer import FULL_BALANCE, permits_search
from brotato_ai.ui.smg_survival import Build, STATS, reroll_fee, stat_changes
from brotato_ai.ui import build_guides
from brotato_ai.ui.loadout_math import (
    EFFECT_IDS, adjust_priority, coupon_savings, effect_id, last_free_roll_value,
)
from brotato_ai.ui.demon_axe import DemonBuild, NightmareDemonBuild
from brotato_ai.ui.entrepreneur import ShotgunBuild
from brotato_ai.ui.roster import PROFILES, RosterBuild, family, main_stat, preferred
from v4.d5_loadout import (DEMON, ENTREPRENEUR, LABEL, PICKER, PISTOL, RANGER, WELL_ROUNDED, native_choice, opening_health,
                           check_display, pistol_action, spare_action, starting_choice, starting_guns, valid_inventory, weapon_label)
from v4.ui_automation import AutoUiController, UiAutomationResult, available_actions, ui_action_message
from v4.fresh_goals import ONE_TIME_GOALS, horde_bonus, preferred_opening, rank
from v4.pair_purchase import (
    INVENTORY, PAIR_ROLES, bow_reservation, enabled_controls, king_promotion, plan_purchase, popup,
)


def tracked_effect(data, name):
    """Only numeric native counters can be compared between shops."""
    table = data.get("tracked_item_effects")
    if isinstance(table, list) and table and isinstance(table[0], dict):
        value = table[0].get(effect_id(name))
        if type(value) in (int, float):
            return value
    return None


def snapshot(path: Path, wave, cash=None):
    """Only read a complete, matching autosave. It may lag the current screen."""
    try:
        data = json.loads(path.read_bytes())["current_run_state"]
        player = data["players_data"][0]
        if data["current_wave"] != wave or (cash is not None and player["gold"] != cash):
            return None
        effects = player["effects"]
        stats = {name: effects.get(key, 0) for name, key in EFFECT_IDS.items()}
        return dict(wave=wave, difficulty=data["current_difficulty"], zone=data["current_zone"],
                    endless=data["is_endless_run"], retries=data["retries"],
                    scaling=data["enemy_scaling"], coop=data["is_coop_run"],
                    character=player["current_character"], level=player["current_level"],
                    gold=player["gold"], hp=player["max_health_end_of_wave"],
                    bag_after_wave=data.get("bonus_gold"), total_bonus_gold=data.get("total_bonus_gold"),
                    character_counter=tracked_effect(data, player["current_character"]),
                    item_counters={name: value for x in player["items"]
                                   if (name := x.get("my_id", "")).startswith("item_")
                                   and (value := tracked_effect(data, name)) is not None},
                    weapon_knockback=[x["stats"].get("knockback") if isinstance(x.get("stats"), dict)
                                      else None for x in player["weapons"]],
                    item_price_modifier=effects.get(effect_id("items_price"), 0),
                    elites_killed=len(data.get("elites_killed_this_run", ())),
                    elite_waves=[e[0] for e in data.get("elites_spawn", ())
                                 if isinstance(e, list) and len(e) >= 2 and e[1] == 0],
                    weapon_damage=[x.get("dmg_dealt_last_wave") for x in player["weapons"]],
                    hordes=[e[0] for e in data.get("elites_spawn", ())
                            if isinstance(e, list) and len(e) >= 2 and e[1] == 1],
                    challenges=data.get("challenges_completed_this_run", []),
                    bosses_killed=len(data.get("bosses_killed_this_run", ())),
                    paid=data["paid_reroll_count"][0], free=data["free_rerolls"][0],
                    weapons=[x["my_id"] for x in player["weapons"]],
                    items=[x["my_id"] for x in player["items"]], stats=stats)
    except (ValueError, IndexError, KeyError, TypeError, OSError):
        return None


def validate(build, character=WELL_ROUNDED, *, difficulty=5):
    if (build["difficulty"] != difficulty or build["retries"] or build["endless"] or build["coop"]
            or build["zone"] != 0 or build["scaling"] != {"health": 1, "damage": 1, "speed": 1}
            or build["character"] != character or not valid_inventory(character, build["weapons"])):
        raise RuntimeError(f"Expected normal-scaling solo {LABEL[character]} {weapon_label(character)} Danger {difficulty}, no retries")


def signature(state):
    return (state["phase"], state["counters"]["materials"],
            tuple(x["id"] for k in ("weapons", "items") for x in state["build"].get(k, ())),
            tuple((a["id"], a.get("choice", {}).get("id"), a.get("choice", {}).get("locked"))
                  for a in state["ui"]["actions"] if a["name"] != "BanButton"))


class ShopReadingTime:
    """Let a viewer see a shop offer before the controller selects it."""

    def __init__(self):
        self.remaining = 2.6
        self.until = 0.
        self.previous = None

    def ready(self, state, now):
        if state["phase"] != "shop":
            return True
        panel = signature(state)
        if panel != self.previous:
            # Spend most of the time on the opening offers and rerolls.
            # The game keeps running and we continue to read fresh frames.
            delay = .85 if self.previous is None else .3
            if self.previous and panel[2] == self.previous[2] and panel[3] != self.previous[3]:
                delay = .55
            delay = min(self.remaining, delay)
            self.remaining -= delay
            self.until = now + delay
            self.previous = panel
        return now >= self.until


def slot(path):
    return path.split("/PanelContainer/")[0].split("/TopButtonsContainer/")[0]


def label(action, source, score=0):
    return dict(action, _policy_source=source, _policy_score=float(score))


def discount_first(ranked, purchase, spendable):
    """Swap two affordable purchases only when Coupon is the next choice.

    Use the undiscounted total. A price estimate cannot justify displacing
    a higher priority offer or spending a reserve. Re-read the native prices
    on the next shop observation, just as for any other purchase.
    """
    item = purchase["choice"]
    if item["id"] == "item_coupon" or item["price"] <= 0:
        return None
    for value, action in ranked:
        c = action["choice"]
        if action is purchase or not action.get("enabled") or not c.get("affordable"):
            continue
        if value <= 0 or c["id"] != "item_coupon" or not 0 < c["price"] <= spendable-item["price"]:
            return None
        if any(e.get("key") == "items_price" and (e.get("value") or 0) < 0 for e in c.get("effects", ())):
            return label(action, "roster", value)
        return None
    return None


class D5Menu(AutoUiController):
    def __init__(self, run_path, output, *, character=WELL_ROUNDED, restart=False, auto_start=False,
                 from_difficulty=False, from_weapon=False, pick_character=False, require_borderless=False, new_profile=False,
                 difficulty=None, objective=None, readable_shop=False):
        super().__init__(build_profile="ranged_sustain", decision_log_path=output/"shop.jsonl")
        self.objective = objective
        self.slow_earned = False
        self.readable_shop = readable_shop
        self.fresh_profile = new_profile
        self.hordes = ()
        self.difficulty = (0 if new_profile else 5) if difficulty is None else difficulty
        if self.difficulty not in range(7):
            raise ValueError("Expected a Danger level from 0 to 5 or Nightmare")
        self.run_path = run_path
        self.output = output
        self.restart = restart
        self.started = False
        self.select_profile(character)
        self.pick_character = pick_character
        self.require_borderless = require_borderless
        self.opened_pistol = False
        self.recycled_pistol = False
        self.spare_open = None
        self.recycled_spares = 0
        self.inventory_views = {}
        self.pair_order = None
        self.skip_pairs = set()
        self.weapon_values = {}
        self.gear_cells = []
        self.setup_views = {}
        self.locks = set()
        self.rejected = set()
        self.upgrade_rolls = 0
        self.builds = {}
        self.shop_wallets = {}
        self.shop_weights = None
        self.shop_reserve_cap = FULL_BALANCE
        self.bait_on_entry = {}
        self.commands = []
        self.starts = []
        self.setup_offset = 3 if from_difficulty else 2 if from_weapon or pick_character else 0
        self.auto_start = (auto_start or bool(self.setup_offset)) and not restart

    def select_profile(self, character):
        self.character = character
        self.stats = Counter(range=60) if character == RANGER else Counter(speed=5, max_hp=5, harvesting=8)
        if character in (DEMON, ENTREPRENEUR) or character in PROFILES:
            self.stats = Counter(max_hp=10)
        self.hp = opening_health(character)

    def next_setup_choice(self, state):
        build = state.get("build", {})
        controls = state.get("ui", {}).get("opening", ())
        step = self.setup_offset + len(self.starts)
        character = self.character
        if self.pick_character and not self.starts:
            character = build.get("character_id")
            if character not in PICKER:
                return None
        scene = state.get("scene")
        if character in PROFILES and step >= 2:
            if build.get("character_id") != character:
                return None
            if scene == "DifficultySelection":
                if character == "character_bull" and self.starts and self.starts[-1]["selection"].startswith("difficulty_"):
                    return None
                return native_choice(controls, 3, f"difficulty_{self.difficulty}")
            if scene == "WeaponSelection":
                if character == "character_beast_master":
                    # This grid contains starter pets on the unarmed hero.
                    # Choose a damage pet first and never retry a selection.
                    selected = {s["selection"] for s in self.starts}
                    for pet in ("item_bonk_dog", "item_lootworm", "item_ratzilla",
                                "item_bot_o_mine", "item_blazemander", "item_catling_gun"):
                        if pet not in selected and (choice := native_choice(controls, 2, pet)):
                            return choice
                    return None
                offered = [c["item"] for c in controls if c.get("button") and c.get("enabled")
                           and family(c.get("item") or "")]
                picks = [s["selection"] for s in self.starts if s["selection"].startswith("weapon_")]
                if getattr(self, "dots_shop", None):
                    sling = next((g for g in offered if family(g) == "slingshot"), None)
                    if not sling:
                        return None
                    return native_choice(controls, 2, sling)
                target = preferred_opening(self.objective, offered)
                if self.fresh_profile and self.difficulty == 5 and not self.objective:
                    target = build_guides.opening(character, offered, picks)
                target = target or preferred(character, offered, picks)
                if target and len(picks) < 12:
                    return native_choice(controls, 2, target)
            return None
        # In 1.2 Ranger selects a second weapon on the same grid.
        if character == RANGER and step >= 3 and build.get("character_id") == RANGER:
            extra = any(e.get("key") == "extra_starting_weapon_choices" and e.get("value", 0) > 0
                        for i in build.get("items", []) for e in i.get("effects", []))
            if scene == "WeaponSelection" and step == 3 and self.starts and extra:
                return (native_choice(controls, 2, "weapon_smg_1")
                        or native_choice(controls, 2, PISTOL))
            if scene == "DifficultySelection" and step == 4:
                return native_choice(controls, 3, f"difficulty_{self.difficulty}")
        choice = (native_choice(controls, step, f"difficulty_{self.difficulty}") if step == 3
                  else starting_choice(controls, step, character))
        if choice and self.setup_offset:
            weapons = [g["id"] for g in build.get("weapons", ())]
            expected = starting_guns(character)
            if step == 2:
                # A passive weapon can already be present before the pick.
                expected = expected[1:] if weapons else []
            if build.get("character_id") != character or sorted(weapons) != sorted(expected):
                raise ValueError("Current selection does not match the requested opening")
            if self.pick_character and not self.starts:
                self.select_profile(character)
                print(f"Selected {LABEL[character]} with {weapon_label(character)}", flush=True)
        return choice

    def sync(self, wave, cash):
        saved = snapshot(self.run_path, wave, cash)
        if saved:
            validate(saved, self.character, difficulty=self.difficulty)
            if self.fresh_profile and wave not in self.builds and saved.get("wave") == wave:
                # Capture the first matching native shop before a purchase
                # replaces weapons and clears their previous wave totals.
                result = {key:saved[key] for key in (
                    "wave", "elites_killed", "elite_waves", "hordes", "weapons", "weapon_damage")}
                # Observation only. A capped list of 32 visible pickups
                # cannot measure the materials carried into the next wave.
                for key in ("bag_after_wave", "total_bonus_gold", "character_counter",
                            "item_counters", "weapon_knockback"):
                    result[key] = saved.get(key)
                result["gear_cells"] = self.gear_cells
                result["unpriced"] = sorted(set(saved["weapons"]).difference(self.weapon_values))
                result["promotions"] = sorted({name for name, n in Counter(saved["weapons"]).items()
                                               if n > 1 and family(name) and not name.endswith("_4")
                                               and name[:-1]+str(int(name[-1])+1) in self.weapon_values})
                with (self.output/"encounters.jsonl").open("a", encoding="utf8") as record:
                    record.write(json.dumps(result)+"\n")
            self.builds[wave] = saved
            self.hordes = saved["hordes"]
            if self.objective == "workshop" and int(effect_id("chal_slow")) in saved["challenges"]:
                self.slow_earned = True
            challenge = ONE_TIME_GOALS.get(self.objective)
            if challenge and int(effect_id(challenge)) in saved["challenges"]:
                self.objective = None
            self.stats = Counter(saved["stats"])
            self.stats["level"] = saved["level"]
        return saved

    def rate_trade(self, build, choice, cash=None):
        if (self.character=="character_streamer" and getattr(self.shop_weights,'structures',False)
                and isinstance(build,RosterBuild) and any(family(g)=='slingshot' for g in build.weapons)):
            from v4.streamer_shop import value_structure
            choice=value_structure(choice)
        if isinstance(build, RosterBuild) and build.items.get("item_torture"):
            choice = build.torture_offer(choice)
            if choice is None:
                return 0. if cash is not None else -1000.
        if (self.fresh_profile and self.difficulty == 5 and not self.objective
                and self.character == "character_arms_dealer" and cash is not None
                and choice.get("id", "").startswith("item_") and isinstance(build, RosterBuild)):
            shop = self.builds.get(build.wave, {})
            reserve = build_guides.arms_reserve(build, shop.get("paid", 0), shop.get("free", 0))
            if reserve and cash - choice.get("price", 0) < reserve:
                return 0.
        # The trophy grants money on critical kills, without XP. There
        # is no shop after the final wave. Preserve builds that turn a
        # held balance into stats and leave special objectives alone.
        if (self.fresh_profile and self.difficulty == 5 and not self.objective
                and build.wave == 19 and choice.get("id") == "item_hunting_trophy"
                and self.character != "character_saver"
                and (not build.items.get("item_padding")
                     or (isinstance(build, RosterBuild) and build.at_hp_cap()))):
            return 0.
        if isinstance(build, RosterBuild) and build.items.get("item_handcuffs"):
            # Baby bought Scar with all 23 available slots filled after
            # W19. A new level cannot be spent on another weapon after
            # the last shop, and capped HP cannot benefit during combat.
            if (self.fresh_profile and self.difficulty == 5 and not self.objective
                    and self.character == "character_baby" and build.wave == 19
                    and choice.get("id") == "item_scar"
                    and build.at_hp_cap()):
                return 0. if cash is not None else -1000.
            adjusted = build.capped_offer(choice)
            if adjusted is not choice and not adjusted["effects"]:
                return 0. if cash is not None else -1000.
            choice = adjusted
        if (self.fresh_profile and self.difficulty == 5 and not self.objective and cash is not None
                and build.wave >= 16 and isinstance(build, RosterBuild)):
            w, name, cost = build.wave, choice.get("id"), choice.get("price", -1)
            saved = self.builds.get(w, {})
            if name == "item_coupon" and cost > 0:
                discount = sum(-e["value"] for e in choice.get("effects", ())
                               if e.get("key") == "items_price" and isinstance(e.get("value"), (float,int)))
                if discount > 0:
                    modifier = saved.get("item_price_modifier", -5 * build.items["item_coupon"])
                    estimate = coupon_savings(w, cash-cost, modifier, discount, self.shop_wallets)
                    if estimate is not None and estimate <= cost:
                        return 0.
            if w == 19 and cost > 0:
                if name in {"item_recycling_machine", "item_crown", "item_piggy_bank", "item_bag"}:
                    return 0.
                if (name == "item_dangerous_bunny" and build.character != "character_farmer"
                        and cost >= last_free_roll_value(saved.get("paid", self._shop_rerolls),
                                                       saved.get("free", 0), self._shop_rerolls,
                                                       cash-cost, self.stats["reroll_price_reduction"])):
                    return 0.
        if (self.character == "character_fisherman" and cash is not None
                and choice.get("id") == "item_bait"):
            # The first native shop charged one material after Fisherman's
            # discount. Bait adds damage, harvesting and future enemies.
            # Check inventory so rerolls cannot add several stacks at once.
            w = build.wave
            count = build.items["item_bait"]
            first = self.bait_on_entry.setdefault(w, count)
            ready = (len(build.guns) >= min(5, w + 1) and build.hp >= 13 + 2 * w
                     and (w < 8 or build.stats["armor"] >= 3 or build.hp >= 50))
            if (ready and count == first and count < 10 and w <= 12
                    and choice.get("price") in (0, 1)):
                return 45.
            return 0.
        score = rank(self.objective, build, choice, cash, slow_earned=self.slow_earned)
        if (self.fresh_profile and self.difficulty == 5 and not self.objective
                and isinstance(build, RosterBuild)):
            score = adjust_priority(build, choice, score, cash, self.weapon_values)
            score = build_guides.priority(build, choice, score, cash)
            from brotato_ai.ui.offense import attack_priority
            score = attack_priority(build, choice, score, cash, self.weapon_values,
                                    build_guides.guide_for(build))
        if (self.fresh_profile and self.difficulty >= 5
                and self.character in (WELL_ROUNDED, RANGER, "character_sick", "character_mutant")
                and len(build.guns) == 6 and score > 0
                and any(0 < w - build.wave <= 5 for w in self.hordes)):
            return score + horde_bonus(build, choice, cash)
        if self.shop_weights and self.character == "character_streamer" and isinstance(build, RosterBuild):
            from v4.streamer_shop import score as shop_score
            return shop_score(self.shop_weights, build, choice, cash, score)
        return score

    def sync_live_stats(self, state):
        # A ring, level gain or other end-of-wave effect is already reflected
        # on the crate and upgrade screens. The shop autosave comes later.
        build = state.get("build", {})
        raw = build.get("stats", {})
        if build.get("character_id") != self.character or not raw:
            return
        current = {k: raw.get("stat_"+k) for k in STATS}
        if not all(isinstance(x, (int, float)) for x in current.values()):
            return
        if current["max_hp"] < 1 or len(set(current.values())) == 1:
            return
        # Keep the special effects such as piercing from the last snapshot.
        for key, value in current.items():
            self.stats[key] = value
        for key in ("engineering", "elemental_damage"):
            if isinstance(raw.get("stat_"+key), (int, float)):
                self.stats[key] = raw["stat_"+key]
        self.hp = current["max_hp"]

    def inventory_action(self, state):
        if self.character == RANGER and not self.recycled_pistol:
            return pistol_action(state, self.opened_pistol)
        if self.objective == "recycle":
            return spare_action(state, self.spare_open)
        return None

    def choose_trade(self, state):
        phase = state["phase"]
        self.weapon_values = state["ui"].get("weapon_values", {}) if state["build"].get("native_stats") else {}
        w, cash = state["wave"]["number"], state["counters"]["materials"]
        saved = None
        if phase == "shop":
            if self.pair_order:
                action = self.pair_order.next_action(state)
                if action or popup(state):
                    return action
                self.skip_pairs.add(self.pair_order.key)
                self.pair_order = None
            if popup(state) and self.character in PROFILES and self.objective != "recycle":
                return None
            if self.spare_open and self.spare_open not in [g["id"] for g in state["build"].get("weapons", ())]:
                self.spare_open = None
            self._enter_shop(state)
            self.shop_wallets.setdefault(w, cash)
            self.gear_cells = [button.get("item") for button in enabled_controls(state)
                               if INVENTORY.fullmatch(button["path"])]
            saved = self.sync(w, cash)
            action = self.inventory_action(state)
            if action:
                return label(action, "starter_pistol" if self.character == RANGER else "recycle_spare")
            if self.spare_open:
                return None
        if not saved or self.character == DEMON or state["build"].get("native_stats"):
            self.sync_live_stats(state)
        if getattr(self, "dots_shop", None) and phase in ("shop", "upgrade"):
            decision = self.dots_shop.choose(self, state, saved)
            if decision or phase == "shop":
                return decision
            # All level-up cards outside the network vocabulary.
        items = Counter(i["id"] for i in state["build"].get("items", ()))
        demon = self.character == DEMON
        entrepreneur = self.character == ENTREPRENEUR
        profile = {DEMON: DemonBuild, ENTREPRENEUR: ShotgunBuild}.get(self.character, Build)
        if demon and self.difficulty == 6:
            profile = NightmareDemonBuild
        guns = tuple(profile.weapon_tier(g["id"]) for g in state["build"].get("weapons", ()))
        if self.character in PROFILES:
            build = RosterBuild.from_state(self.character, w, self.stats, items, self.hp, state["build"])
            guns = build.guns
        else:
            build = profile(w, guns, self.stats, items, self.hp)
        actions = state["ui"]["actions"]
        guided = (self.fresh_profile and self.difficulty == 5 and not self.objective
                  and isinstance(build, RosterBuild) and self.character in build_guides.GUIDES)
        protected = build_guides.reserve(build) if guided else 0
        if (guided and self.shop_weights and self.character == "character_streamer"
                and 4 <= len(build.weapons) <= 6 and all(family(g)=="slingshot" for g in build.weapons)):
            build.streamer_reserve_cap = self.shop_reserve_cap
            linked=getattr(self.shop_weights,'reserve',None)
            if linked and len(build.weapons)==6 and 5<=w<=7:
                build.streamer_reserve_cap=linked
            protected = min(protected, build.streamer_reserve_cap)
        roll = available_actions(state, "reroll")
        if phase == "item_found":
            take = available_actions(state, "take_item")
            discard = available_actions(state, "recycle_item")
            if not take and not discard:
                return None
            score = self.rate_trade(build, take[0]["choice"]) if take and take[0].get("choice") else -100
            if take and score >= (1.5 if w == 19 else 6 if entrepreneur else 3):
                return label(take[0], "crate", score)
            return label(discard[0], "recycle", score) if discard else None
        if phase == "upgrade":
            choices = [a for a in available_actions(state, "upgrade_choice") if a.get("choice")]
            if not choices:
                return None
            if guided and self.character == "character_chunky":
                # The Chopper guide directs level-ups to HP. Keep only
                # real, positive options and use the native order for ties.
                health = max(choices, key=lambda a: stat_changes(a["choice"])["max_hp"])
                if stat_changes(health["choice"])["max_hp"] > 0 and not build.at_hp_cap():
                    return label(health, "stat_gain", self.rate_trade(build, health["choice"]))
            best = max(choices, key=lambda a: self.rate_trade(build, a["choice"]))
            score = self.rate_trade(build, best["choice"])
            tier = max(a["choice"]["tier"] for a in choices)
            target = (5.5 if w < 4 else 6.8) + 3 * tier
            if demon:
                target = 8 + 2.3 * tier
            elif w < 10 and self.stats["ranged_damage"] < 1.25*w and self.character not in PROFILES:
                target += 4
            target = min(14, target)
            upgrade = best["choice"]
            if (guided and self.character == "character_bull" and 4 <= w <= 13
                    and self.upgrade_rolls == 0 and cash >= max(60, 8*w)
                    and self.stats["hp_regeneration"] < 50 and self.stats["speed"] < 34):
                # A W11 pursuer costs 9 HP every contact at 16 armor.
                # 50 regen repays one in 2s. A 34% speed bonus outruns
                # the 600px/s chase. Allow one cheap roll for either
                # while below both, keeping strong defense offers.
                stats = stat_changes(upgrade)
                if not (stats["hp_regeneration"] > 0 or stats["speed"] > 0
                        or stats["max_hp"] >= 6 or stats["dodge"] >= 6 or stats["armor"] >= 2):
                    target = 14
            if ((self.character not in PROFILES and upgrade["id"].startswith("upgrade_ranged_damage"))
                    or (w >= 11 and (stat_changes(upgrade)["percent_damage"] >= 10
                                     or stat_changes(upgrade)["attack_speed"] >= 10))):
                target = 0
            # Keep early upgrade rerolls from displacing weapons.
            fee = reroll_fee(w, self.upgrade_rolls)
            seek_bull = (guided and self.character == "character_bull" and self.upgrade_rolls == 0
                         and seek_bull_upgrade(build, score, stat_changes(upgrade), cash, fee))
            budget = max(44, 3*w) + fee
            if demon:
                budget = max(14, 2*w) + reroll_fee(w, self.upgrade_rolls)
            if entrepreneur:
                budget = max(24, 3*w) + reroll_fee(w, self.upgrade_rolls)
            seek_health = False
            if (guided and self.character == "character_chunky" and len(guns) == 6
                    and not build.at_hp_cap() and self.upgrade_rolls < 2):
                # Two opportunities for HP after the six Choppers. Keep
                # a strong Luck or Armor fallback and a normal shop budget.
                d = stat_changes(upgrade)
                seek_health = d["luck"] <= 0 and d["armor"] <= 0
            if (roll and cash-protected >= budget and self.upgrade_rolls < (2 if w <= 3 else 3)
                    and (seek_health or seek_bull or score < target)):
                return label(roll[0], "upgrade_refresh", score)
            return label(best, "stat_gain", score)
        if phase != "shop":
            return None
        if self.objective == "reckless" and demon and w <= 2 and self.hp == 1:
            return next(iter(available_actions(state, "next_wave")), None)
        if (self.objective == "bank" and 7 <= w < 19 and len(guns) >= 5
                and not getattr(self, "saved_enough", False)):
            self.saved_enough = cash >= 3000
            if not self.saved_enough:
                return next(iter(available_actions(state, "next_wave")), None)
        offers = [a for a in actions if a.get("name") == "BuyButton" and a.get("role") == "buy"
                  and a.get("choice") and a["id"].startswith("/")
                  and (a["id"], a["choice"]["id"], cash) not in self.rejected]
        ranked = sorted(((self.rate_trade(build, a["choice"], cash), a) for a in offers),
                        key=lambda pair: pair[0], reverse=True)
        if protected:
            purchase = build_guides.streamer_purchase(
                build, ranked, cash, self.shop_wallets[w], protected, saved or {})
            if purchase:
                value, action = purchase
                return label(action, "streamer_investment", value)
        if self.fresh_profile and not self.objective and self.difficulty == 5:
            order = king_promotion(state, build, self.skip_pairs) or plan_purchase(state, build, ranked, self.skip_pairs)
            if order:
                self.pair_order = order
                return label(order.opening(state), "combine_purchase", order.comparison.priority(w))
        locks = {slot(a["id"]): a for a in available_actions(state, "lock")
                 if a["name"] == "LockButton" and not a.get("pressed")}
        locked = sum(bool(a["choice"].get("locked")) for a in offers)
        if guided and locked and roll:
            # After advancing a wave the game moves reserved items to the
            # leftmost slots. Match the original reservation by ID and the
            # *current* button by slot. Never touch a weapon reservation.
            held = {slot(a["id"]): a for a in available_actions(state, "lock")
                    if a["name"] == "LockButton" and a.get("pressed")}
            own = {name for wave, _, name in self.locks if wave < w}
            for value, action in ranked:
                c = action["choice"]
                name, cell = c["id"], slot(action["id"])
                if (value <= 0 and name.startswith("item_") and name in own and c.get("locked")
                        and c.get("affordable") and action.get("enabled") and cell in held
                        and (w, cell, name) not in self.locks):
                    return dict(label(held[cell], "release_offer"), _target=name)
        # Knight rolled away the money for a locked sword and bought two
        # utility items while still fighting with one weapon in wave three.
        # Keep the cash for a useful reserved weapon. Cheaper weapons on
        # this screen and free rerolls remain available.
        filling = guided and build_guides.filling_slots(build)
        save_for_weapon = (self.fresh_profile and self.character in PROFILES
                           and self.character != "character_arms_dealer"
                           and (filling or (w <= 4 and len(guns) < min(3, build.slots)))
                           and any(value >= 55 and a["choice"].get("locked")
                                   and a["choice"]["id"].startswith("weapon_")
                                   and a["choice"]["price"] > cash for value, a in ranked))
        for value, action in ranked:
            c = action["choice"]
            if value <= 0:
                break
            if save_for_weapon and not c["id"].startswith("weapon_") and c["price"] > 0:
                continue
            if filling and build_guides.starter_budget(build, c, cash, self._shop_rerolls):
                continue
            if (action["enabled"] and c.get("affordable")
                    and 0 <= c["price"] <= (self.hp if demon else max(0, cash-protected))):
                if (guided and w < 16 and not filling and not save_for_weapon
                        and self.character not in {"character_king", "character_hunter"}
                        and c["id"].startswith("item_")):
                    coupon = discount_first(ranked, action, cash-protected)
                    if coupon:
                        return coupon
                policy = {DEMON: "ghost_axe", ENTREPRENEUR: "shotgun"}.get(self.character, "smg_build")
                if self.character in PROFILES:
                    policy = "roster"
                return label(action, policy, value)
            # A Streamer can afford the button yet lose stationary income
            # by paying. Use the same available balance for locks and buys.
            if (protected and w <= 10 and self.shop_wallets[w] < FULL_BALANCE
                    and not build_guides.streamer_target(build, c)):
                continue
            if (w < 19 and locked < 2 and not c.get("locked") and max(0, cash-protected) < c["price"]
                    and value >= 10 and slot(action["id"]) in locks
                    and (w, slot(action["id"]), c["id"]) not in self.locks):
                return dict(label(locks[slot(action["id"])], "reserve_offer", value), _target=c["id"])
        if guided and self.character == "character_hunter" and w < 19 and locked < 2:
            candidates = []
            for _, action in ranked:
                cell, name = slot(action["id"]), action["choice"]["id"]
                if cell in locks and (w, cell, name) not in self.locks:
                    score = bow_reservation(state, build, action, self.skip_pairs)
                    if score > 0:
                        candidates.append(dict(label(locks[cell], "reserve_offer", score), _target=name))
            if candidates:
                return max(candidates, key=lambda a: a["_policy_score"])
        # Lucky passed a Bait at 26 HP and never saw another. If we're
        # nearly ready, reserve one until the normal 28 HP check passes.
        # Leave at least two slots for weapons and other purchases.
        if (self.objective == "bait" and 4 <= w <= 10 and 21 <= self.hp < 28
                and len(guns) >= 5 and items["item_bait"] < 2 and locked < 2
                and not any(a["choice"]["id"] == "item_bait" and a["choice"].get("locked")
                            for a in offers)):
            for action in offers:
                cell = slot(action["id"])
                if (action["choice"]["id"] == "item_bait" and cell in locks
                        and (w, cell, "item_bait") not in self.locks):
                    return dict(label(locks[cell], "reserve_offer"), _target="item_bait")
        free = saved["free"] if saved else 0
        paid = saved["paid"] if saved else self._shop_rerolls
        fee = reroll_fee(w, paid, free, self.stats["reroll_price_reduction"])
        if save_for_weapon and fee:
            return next(iter(available_actions(state, "next_wave")), None)
        if (protected and roll and permits_search(self.shop_wallets[w], cash, fee, w, self._shop_rerolls)):
            return label(roll[0], "shop_refresh", fee)
        if entrepreneur:
            # A final roll can still find a weapon to lock for the next shop.
            if roll and self._shop_rerolls < 14 and cash >= fee and (w < 19 or cash >= fee + 22):
                return label(roll[0], "shop_refresh", fee)
            return next(iter(available_actions(state, "next_wave")), None)
        if demon:
            if roll and self._shop_rerolls < 12 and build.allow_roll(cash, fee, self._shop_rerolls):
                return label(roll[0], "shop_refresh", fee)
            return next(iter(available_actions(state, "next_wave")), None)
        slots = build.slots if self.character in PROFILES else 6
        reserve = 19 + 3*w if len(guns) < slots else (21 + 3*w if w < 6 else 15 + 4*w)
        if filling and self._shop_rerolls < 2:
            # A matching weapon that is just out of reach can still be
            # locked. Keep at least half of its expected cost for next shop.
            reserve = 9 + 2*w
        if self.character == "character_arms_dealer" and len(guns) < 4:
            reserve = 12
        if self.character in ("character_saver", "character_streamer") and 4 <= w < 16:
            # Preserve the base reroll budget. Apply the same learned ceiling
            # to the extra interest reserve and to the item price gate.
            reserve = max(reserve, min(reserve + (w-3)*30, build.streamer_reserve_cap))
        if w == 19:
            reserve = 38
        if protected:
            reserve = max(reserve, protected)
        if items["item_piggy_bank"] and 5 <= w <= 13 and len(guns) == 6:
            reserve += 15 * (w - 4)
        # A Piggy Bank reserve pays off only if we survive the first elite
        # or horde. Look for an extra damage or armor offer before that wave.
        fee_fraction = .42 if w == 19 else .23
        if self.objective == "bait" and 5 <= w <= 18 and self.hp >= 28 and items["item_bait"] < 2:
            # Leave enough to lock the next offer, with a modest extra
            # reroll budget while both the build and the shop are ready.
            reserve, fee_fraction = min(reserve, 32), .36
        if 9 <= w <= 11 and len(guns) == 6:
            defensive = self.character in ("character_saver", "character_streamer", "character_pacifist")
            low_armor = self.stats["armor"] < 3 and self.character != "character_ghost"
            ranged = self.character not in PROFILES or main_stat(self.character, build.weapons) == "ranged_damage"
            low_firepower = ranged and (self.stats["ranged_damage"] < 1.2*w
                                        or not (self.stats["piercing"] or self.stats["bounce"]))
            if not defensive and (low_armor or low_firepower):
                reserve, fee_fraction = 42, .31
        # At 2,048 harvesting Farmer still had 2,133 materials after
        # ten rolls. Use some of that surplus before the next wave.
        # With Padding, keeping the balance grants HP only with headroom.
        surplus = (self.character == "character_farmer" and w >= 13
                   and (not items["item_padding"] or build.at_hp_cap())
                   and cash >= (400 if w < 19 else 0))
        roll_limit = 20 if surplus else 10
        if (roll and self._shop_rerolls < roll_limit and (free or (
                cash >= fee + reserve and (len(guns) < slots or fee <= cash * fee_fraction)))):
            return label(roll[0], "shop_refresh", fee)
        return next(iter(available_actions(state, "next_wave")), None)

    def advance(self, server, state, sequence, timeout_sec, *, allow_restart=False):
        if allow_restart and self.require_borderless:
            hello = server.last_hello or {}
            if not check_display(hello):
                raise RuntimeError(f"Borderless screen check failed before setup: {hello.get('display')}")
            print("Verified borderless", hello["display"], flush=True)
        observed, sent, confirmed = [], [], []
        start = time.monotonic()
        pending = None
        failed = 0
        next_setup = start + .5
        notice = False
        reading = ShopReadingTime() if self.readable_shop and not allow_restart else None
        while state["phase"] != "combat":
            now = time.monotonic()
            if now-start > (timeout_sec if allow_restart else 75):
                raise TimeoutError(f"Stuck in {state['phase']}")
            phase = state["phase"]
            if phase == "shop" and (self.objective == "recycle" or
                                    (self.character == RANGER and not self.recycled_pistol)):
                controls = state["ui"].get("inventory", ())
                step = "dialog" if self.opened_pistol or self.spare_open else "weapons"
                if controls and len(controls) > len(self.inventory_views.get(step, [])):
                    self.inventory_views[step] = controls
                    (self.output/"inventory.json").write_text(json.dumps(self.inventory_views, indent=2), encoding="utf8")
                action = self.inventory_action(state)
                if action:
                    ui = state["ui"]
                    # Include the native inventory button in the same audit
                    # as the rest of the buttons on this exact screen.
                    others = [a for a in ui["actions"] if a["id"] != action["id"]]
                    state = dict(state, ui=dict(ui, actions=others + [action]))
            if allow_restart and self.auto_start and phase == "menu" and now >= next_setup:
                scene = state.get("scene", "")
                options = [c["item"] for c in state.get("ui", {}).get("opening", ())
                           if c.get("item") and c.get("enabled") and c.get("button")]
                if options and len(options) > len(self.setup_views.get(scene, {}).get("options", ())):
                    self.setup_views[scene] = dict(options=options, build=state.get("build", {}))
                    (self.output/"options.json").write_text(json.dumps(self.setup_views, indent=2), encoding="utf8")
                choice = self.next_setup_choice(state)
                if choice:
                    sequence += 1
                    server.send(ui_action_message(choice["path"], sequence), timeout_sec=5)
                    self.starts.append(choice)
                    sent.append(choice["selection"])
                    print("Setup", choice["selection"], flush=True)
                    next_setup = time.monotonic() + .6
                    notice = False
                elif now > next_setup + 5 and not notice:
                    if self.pick_character and not self.starts:
                        print("Choose Start and a supported character: " + ", ".join(LABEL[c] for c in LABEL if c in PICKER), flush=True)
                    else:
                        print(f"Waiting for {LABEL[self.character]}, {weapon_label(self.character)}, Danger {self.difficulty} in Crash Zone. "
                              "Finish selecting the loadout in the game.", flush=True)
                    notice = True
            if phase in ("victory", "game_over") and not allow_restart:
                break
            if pending and now-last >= .16:
                prev, action = pending
                role = action["role"]
                current = signature(state)
                changed = prev != current
                if self.pair_order and (role in PAIR_ROLES or role == "buy"):
                    changed = self.pair_order.confirmed(state, role)
                    finished = self.pair_order.promotion_only and role in ("combine_pair", "close_pair") and not popup(state)
                    if changed and (role in ("cancel_pair", "buy") or finished):
                        if role == "cancel_pair":
                            self.skip_pairs.add(self.pair_order.key)
                        self.pair_order = None
                elif role == "buy":
                    # A Demon purchase leaves the reroll material balance unchanged.
                    changed = prev[2] != current[2] and (self.character == DEMON or prev[1] > current[1])
                elif role == "open_spare":
                    button = self.inventory_action(state)
                    changed = bool(button and button["role"] == "recycle_spare")
                elif role == "recycle_spare":
                    changed = self.spare_open in prev[2] and self.spare_open not in current[2]
                    if changed:
                        self.spare_open = None
                        self.recycled_spares += 1
                        if self.recycled_spares >= 12:
                            self.objective = None
                elif role == "reroll":
                    changed = prev[3] != current[3]
                if changed:
                    confirmed.append(role)
                    pending = None
                    failed = 0
                    if role in ("buy", "upgrade_choice", "take_item"):
                        delta = stat_changes(action.get("choice", {}))
                        self.stats.update(delta)
                        self.hp += delta["max_hp"]
                    if role == "upgrade_choice":
                        self.upgrade_rolls = 0
                elif now-last > .96:
                    failed += 1
                    if self.pair_order:
                        # Keep the response to a failed click for comparison
                        # against the exact inventory and price we requested.
                        view = dict(role=role, wave=state["wave"]["number"], phase=phase,
                                    tick=state["tick"], cash=state["counters"]["materials"],
                                    weapons=[w["id"] for w in state["build"].get("weapons", ())],
                                    controls=state["ui"].get("inventory", []),
                                    merge=[a["id"] for a in state["ui"].get("actions", ())
                                           if a["role"] == "merge" or "/ItemPopup/" in a["id"]])
                        with (self.output/"combination-response.jsonl").open("a", encoding="utf8") as record:
                            record.write(json.dumps(view, ensure_ascii=False) + "\n")
                        self.skip_pairs.add(self.pair_order.key)
                        self.pair_order.cancelled = True
                        if not popup(state):
                            self.pair_order = None
                    if role == "open_spare":
                        self.spare_open = None
                    if role == "recycle_spare":
                        self.spare_open = None
                        if failed >= 2:
                            self.objective = None
                    if role == "buy":
                        self.rejected.add((action["id"], action["choice"]["id"], prev[1]))
                    pending = None
                    print("No change", role, action["id"], flush=True)
            if not pending and (reading is None or reading.ready(state, now)):
                action = None
                if allow_restart:
                    if getattr(self, "saved", None) and phase == "menu" and not self.started:
                        action = next(iter(available_actions(state, "resume")), None)
                        if action:
                            self.started = True
                    elif getattr(self, "saved", None) and phase == "shop":
                        action = self.choose_trade(state) if self.objective == "recycle" else next(
                            iter(available_actions(state, "next_wave")), None)
                    elif self.restart and not self.started and phase == "game_over":
                        action = next((a for a in available_actions(state, "restart")
                                       if a["name"] == "RestartButton"
                                       and "retry" not in a["id"].lower()), None)
                elif failed >= 2 and phase == "shop" and not self.pair_order:
                    action = next(iter(available_actions(state, "next_wave")), None)
                elif phase in ("shop", "upgrade", "item_found"):
                    action = self.choose_trade(state)
                if action:
                    role = action["role"]
                    w = state["wave"]["number"]
                    cash = state["counters"]["materials"]
                    name = action.get("_target") or action.get("choice", {}).get("id", action["name"])
                    if role == "restart":
                        if self.started or not allow_restart or not self.restart:
                            raise RuntimeError("Attempted retry")
                        self.started = True
                    if role == "lock":
                        self.locks.add((w, slot(action["id"]), name))
                    if role == "open_pistol":
                        self.opened_pistol = True
                    if role == "open_spare":
                        self.spare_open = name
                    if role == "recycle_pistol":
                        self.recycled_pistol = True
                    if phase == "upgrade" and role == "reroll":
                        self.upgrade_rolls += 1
                    if role == "next_wave":
                        self.sync(w, cash)
                    if role in PAIR_ROLES:
                        # Audit the visible inventory button on the exact
                        # screen that supplied it. Never infer a popup id.
                        ui = state["ui"]
                        buttons = [b for b in ui["inventory"] if b.get("button") and b.get("enabled")
                                   and b["path"] == action["id"]]
                        if len(buttons) != 1 or not self.pair_order:
                            raise RuntimeError("Unverified inventory selection")
                        others = [a for a in ui["actions"] if a["id"] != action["id"]]
                        state = dict(state, ui=dict(ui, actions=others+[action]))
                        order = self.pair_order
                        comparison = order.comparison
                        audit = dict(wave=w, cash=cash, role=role, item=order.item,
                                     price=comparison.price, held=order.held, final=comparison.final,
                                     before=comparison.before.dps, after=comparison.after.dps,
                                     button=buttons[0], popup=popup(state))
                        with (self.output/"combinations.jsonl").open("a", encoding="utf8") as record:
                            record.write(json.dumps(audit, ensure_ascii=False)+"\n")
                    sequence += 1
                    server.send(ui_action_message(action["id"], sequence), timeout_sec=5)
                    self.mark_sent(state, action)
                    sent.append(role)
                    self.commands.append((w, phase, role, action["id"]))
                    print("UI", w, phase, cash, role, name, round(action.get("_policy_score", 0), 2), flush=True)
                    last = time.monotonic()
                    pending = (signature(state), action)
            state = server.wait_for_state(timeout_sec=10, after_tick=state["tick"])
            if not allow_restart:
                observed.append(state)
        return UiAutomationResult(state, sequence, observed, sent, confirmed)
