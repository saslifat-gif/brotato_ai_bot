"""Native UI only. Do not accept a retry, restore a save, or buy via BanButton."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from brotato_ai.ui.smg_survival import Build, SPECIAL, STATS, reroll_fee, stat_changes
from brotato_ai.ui.demon_axe import DemonBuild
from brotato_ai.ui.entrepreneur import ShotgunBuild
from brotato_ai.ui.roster import PROFILES, RosterBuild, family, main_stat, preferred
from v4.d5_loadout import (DEMON, ENTREPRENEUR, LABEL, PICKER, PISTOL, RANGER, WELL_ROUNDED, native_choice, opening_health,
                           check_display, pistol_action, starting_choice, starting_guns, valid_inventory, weapon_label)
from v4.ui_automation import AutoUiController, UiAutomationResult, available_actions, ui_action_message


def effect_id(name):
    value = 5381
    for char in name:
        value = (33 * value + ord(char)) & 0xffffffff
    return str(value)


BUILD_STATS = STATS + ("engineering", "elemental_damage")
EFFECT_IDS = {name: effect_id("stat_" + name if name in BUILD_STATS else name)
              for name in BUILD_STATS + SPECIAL}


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
                    elites_killed=len(data.get("elites_killed_this_run", ())),
                    bosses_killed=len(data.get("bosses_killed_this_run", ())),
                    paid=data["paid_reroll_count"][0], free=data["free_rerolls"][0],
                    weapons=[x["my_id"] for x in player["weapons"]],
                    items=[x["my_id"] for x in player["items"]], stats=stats)
    except (ValueError, IndexError, KeyError, TypeError, OSError):
        return None


def validate(build, character=WELL_ROUNDED):
    if (build["difficulty"] != 5 or build["retries"] or build["endless"] or build["coop"]
            or build["zone"] != 0 or build["scaling"] != {"health": 1, "damage": 1, "speed": 1}
            or build["character"] != character or not valid_inventory(character, build["weapons"])):
        raise RuntimeError(f"Expected normal-scaling solo {LABEL[character]} {weapon_label(character)} Danger 5, no retries")


def signature(state):
    return (state["phase"], state["counters"]["materials"],
            tuple(x["id"] for k in ("weapons", "items") for x in state["build"].get(k, ())),
            tuple((a["id"], a.get("choice", {}).get("id"), a.get("choice", {}).get("locked"))
                  for a in state["ui"]["actions"] if a["name"] != "BanButton"))


def slot(path):
    return path.split("/PanelContainer/")[0].split("/TopButtonsContainer/")[0]


def label(action, source, score=0):
    return dict(action, _policy_source=source, _policy_score=float(score))


class D5Menu(AutoUiController):
    def __init__(self, run_path, output, *, character=WELL_ROUNDED, restart=False, auto_start=False,
                 from_difficulty=False, from_weapon=False, pick_character=False, require_borderless=False):
        super().__init__(build_profile="ranged_sustain", decision_log_path=output/"shop.jsonl")
        self.run_path = run_path
        self.output = output
        self.restart = restart
        self.started = False
        self.select_profile(character)
        self.pick_character = pick_character
        self.require_borderless = require_borderless
        self.opened_pistol = False
        self.recycled_pistol = False
        self.inventory_views = {}
        self.setup_views = {}
        self.locks = set()
        self.rejected = set()
        self.upgrade_rolls = 0
        self.builds = {}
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
                return native_choice(controls, 3, "difficulty_5")
            if scene == "WeaponSelection":
                offered = [c["item"] for c in controls if c.get("button") and c.get("enabled")
                           and family(c.get("item") or "")]
                picks = [s["selection"] for s in self.starts if s["selection"].startswith("weapon_")]
                target = preferred(character, offered, picks)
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
                return native_choice(controls, 3, "difficulty_5")
        choice = starting_choice(controls, step, character)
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
            validate(saved, self.character)
            self.builds[wave] = saved
            self.stats = Counter(saved["stats"])
            self.stats["level"] = saved["level"]
        return saved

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

    def choose_trade(self, state):
        phase = state["phase"]
        w, cash = state["wave"]["number"], state["counters"]["materials"]
        saved = None
        if phase == "shop":
            self._enter_shop(state)
            saved = self.sync(w, cash)
            if self.character == RANGER and not self.recycled_pistol:
                action = pistol_action(state, self.opened_pistol)
                if action:
                    return label(action, "starter_pistol")
        if not saved or self.character == DEMON:
            self.sync_live_stats(state)
        items = Counter(i["id"] for i in state["build"].get("items", ()))
        demon = self.character == DEMON
        entrepreneur = self.character == ENTREPRENEUR
        profile = {DEMON: DemonBuild, ENTREPRENEUR: ShotgunBuild}.get(self.character, Build)
        guns = tuple(profile.weapon_tier(g["id"]) for g in state["build"].get("weapons", ()))
        if self.character in PROFILES:
            build = RosterBuild.from_state(self.character, w, self.stats, items, self.hp, state["build"])
            guns = build.guns
        else:
            build = profile(w, guns, self.stats, items, self.hp)
        actions = state["ui"]["actions"]
        roll = available_actions(state, "reroll")
        if phase == "item_found":
            take = available_actions(state, "take_item")
            discard = available_actions(state, "recycle_item")
            if not take and not discard:
                return None
            score = build.score(take[0]["choice"]) if take and take[0].get("choice") else -100
            if take and score >= (1.5 if w == 19 else 6 if entrepreneur else 3):
                return label(take[0], "crate", score)
            return label(discard[0], "recycle", score) if discard else None
        if phase == "upgrade":
            choices = [a for a in available_actions(state, "upgrade_choice") if a.get("choice")]
            if not choices:
                return None
            best = max(choices, key=lambda a: build.score(a["choice"]))
            score = build.score(best["choice"])
            tier = max(a["choice"]["tier"] for a in choices)
            target = (5.5 if w < 4 else 6.8) + 3 * tier
            if demon:
                target = 8 + 2.3 * tier
            elif w < 10 and self.stats["ranged_damage"] < 1.25*w and self.character not in PROFILES:
                target += 4
            target = min(14, target)
            upgrade = best["choice"]
            if ((self.character not in PROFILES and upgrade["id"].startswith("upgrade_ranged_damage"))
                    or (w >= 11 and (stat_changes(upgrade)["percent_damage"] >= 10
                                     or stat_changes(upgrade)["attack_speed"] >= 10))):
                target = 0
            # Keep early upgrade rerolls from displacing weapons.
            budget = max(44, 3*w) + reroll_fee(w, self.upgrade_rolls)
            if demon:
                budget = max(14, 2*w) + reroll_fee(w, self.upgrade_rolls)
            if entrepreneur:
                budget = max(24, 3*w) + reroll_fee(w, self.upgrade_rolls)
            if roll and cash >= budget and self.upgrade_rolls < (2 if w <= 3 else 3) and score < target:
                return label(roll[0], "upgrade_refresh", score)
            return label(best, "stat_gain", score)
        if phase != "shop":
            return None
        offers = [a for a in actions if a.get("name") == "BuyButton" and a.get("role") == "buy"
                  and a.get("choice") and a["id"].startswith("/")
                  and (a["id"], a["choice"]["id"], cash) not in self.rejected]
        ranked = sorted(((build.buy_priority(a["choice"], cash), a) for a in offers),
                        key=lambda pair: pair[0], reverse=True)
        locks = {slot(a["id"]): a for a in available_actions(state, "lock")
                 if a["name"] == "LockButton" and not a.get("pressed")}
        locked = sum(bool(a["choice"].get("locked")) for a in offers)
        for value, action in ranked:
            c = action["choice"]
            if value <= 0:
                break
            if action["enabled"] and c.get("affordable") and 0 <= c["price"] <= (self.hp if demon else cash):
                policy = {DEMON: "ghost_axe", ENTREPRENEUR: "shotgun"}.get(self.character, "smg_build")
                if self.character in PROFILES:
                    policy = "roster"
                return label(action, policy, value)
            if (w < 19 and locked < 2 and not c.get("locked") and cash < c["price"]
                    and value >= 10 and slot(action["id"]) in locks
                    and (w, slot(action["id"]), c["id"]) not in self.locks):
                return dict(label(locks[slot(action["id"])], "reserve_offer", value), _target=c["id"])
        free = saved["free"] if saved else 0
        paid = saved["paid"] if saved else self._shop_rerolls
        fee = reroll_fee(w, paid, free, self.stats["reroll_price_reduction"])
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
        if self.character == "character_arms_dealer" and len(guns) < 4:
            reserve = 12
        if self.character in ("character_saver", "character_streamer") and 4 <= w < 16:
            reserve += (w-3)*30
        if w == 19:
            reserve = 38
        if items["item_piggy_bank"] and 5 <= w <= 13 and len(guns) == 6:
            reserve += 15 * (w - 4)
        # A Piggy Bank reserve pays off only if we survive the first elite
        # or horde. Look for an extra damage or armor offer before that wave.
        fee_fraction = .42 if w == 19 else .23
        if 9 <= w <= 11 and len(guns) == 6:
            defensive = self.character in ("character_saver", "character_streamer", "character_pacifist")
            low_armor = self.stats["armor"] < 3 and self.character != "character_ghost"
            ranged = self.character not in PROFILES or main_stat(self.character, build.weapons) == "ranged_damage"
            low_firepower = ranged and (self.stats["ranged_damage"] < 1.2*w
                                        or not (self.stats["piercing"] or self.stats["bounce"]))
            if not defensive and (low_armor or low_firepower):
                reserve, fee_fraction = 42, .31
        if (roll and self._shop_rerolls < 10 and (free or (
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
        while state["phase"] != "combat":
            now = time.monotonic()
            if now-start > (timeout_sec if allow_restart else 75):
                raise TimeoutError(f"Stuck in {state['phase']}")
            phase = state["phase"]
            if phase == "shop" and self.character == RANGER and not self.recycled_pistol:
                controls = state["ui"].get("inventory", ())
                step = "dialog" if self.opened_pistol else "weapons"
                if controls and len(controls) > len(self.inventory_views.get(step, [])):
                    self.inventory_views[step] = controls
                    (self.output/"inventory.json").write_text(json.dumps(self.inventory_views, indent=2), encoding="utf8")
                action = pistol_action(state, self.opened_pistol)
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
                        print(f"Waiting for {LABEL[self.character]}, {weapon_label(self.character)}, Danger 5 in Crash Zone. "
                              "Finish selecting the loadout in the game.", flush=True)
                    notice = True
            if phase in ("victory", "game_over") and not allow_restart:
                break
            if pending and now-last >= .16:
                prev, action = pending
                role = action["role"]
                current = signature(state)
                changed = prev != current
                if role == "buy":
                    # A Demon purchase leaves the reroll material balance unchanged.
                    changed = prev[2] != current[2] and (self.character == DEMON or prev[1] > current[1])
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
                    if role == "buy":
                        self.rejected.add((action["id"], action["choice"]["id"], prev[1]))
                    pending = None
                    print("No change", role, action["id"], flush=True)
            if not pending:
                action = None
                if allow_restart:
                    if self.restart and not self.started and phase == "game_over":
                        action = next((a for a in available_actions(state, "restart")
                                       if a["name"] == "RestartButton"
                                       and "retry" not in a["id"].lower()), None)
                elif failed >= 2 and phase == "shop":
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
                    if role == "recycle_pistol":
                        self.recycled_pistol = True
                    if phase == "upgrade" and role == "reroll":
                        self.upgrade_rolls += 1
                    if role == "next_wave":
                        self.sync(w, cash)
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
