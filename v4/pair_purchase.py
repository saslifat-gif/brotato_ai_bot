"""Verify a single native combination and any linked shop purchase."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import re

from brotato_ai.ui.loadout_math import Comparison, after_merge, compare_pairs, eligible, evaluate
from brotato_ai.ui.roster import RosterBuild, family


INVENTORY = re.compile(
    r"/root/Shop/Content/[\w@/]+/WeaponsContainer/[\w@/]+/Elements/(?:InventoryElement|@InventoryElement@\d+)")
DIALOG = "/root/Shop/Content/ItemPopup/ItemPanelUI/MarginContainer/VBoxContainer/"
PAIR_ROLES = frozenset(("open_pair", "combine_pair", "close_pair", "cancel_pair"))


def enabled_controls(state):
    return [a for a in state["ui"].get("inventory", ())
            if a.get("enabled") and a.get("button") and isinstance(a.get("path"), str)]


def popup(state):
    return [a for a in enabled_controls(state) if a["path"].startswith(DIALOG)]


def inventory_action(control, role, name):
    path = control["path"]
    return dict(id=path, name=path.rsplit("/", 1)[-1], role=role,
                enabled=True, choice=dict(id=name), _policy_source="combine_purchase")


def shop_button(action):
    path = action.get("id", "")
    return (action.get("role") == "buy" and action.get("name") == "BuyButton"
            and path.startswith("/root/Shop/Content/") and path.endswith("/BuyButton")
            and "/ShopItemsContainer/" in path and ".." not in path
            and not any(k in path.lower() for k in ("banbutton", "retry", "discard", "itempopup")))


def native_offer(action, budget):
    """The game leaves a sold weapon visible, affordable and disabled."""
    c = action.get("choice") or {}
    return (shop_button(action) and action.get("enabled") and c.get("affordable")
            and 0 < c.get("price", -1) <= budget)


def equipment(state):
    return tuple(w["id"] for w in state["build"].get("weapons", ()))


@dataclass
class PairPurchase:
    wave: int
    cash: int
    held: tuple[str, ...]
    path: str
    item: str
    comparison: Comparison
    cancelled: bool = False
    character: str = ""

    @property
    def promotion_only(self):
        return not self.path

    @property
    def key(self):
        return (self.wave, tuple(sorted(self.held)), self.item)

    def owns(self, state, stage):
        current = Counter(equipment(state))
        if stage == "before":
            return current == Counter(self.held)
        if stage == "merged":
            return current == Counter(after_merge(self.held, self.comparison.pair))
        if stage == "bought":
            return current == Counter(self.comparison.final)
        raise ValueError(stage)

    def opening(self, state):
        if popup(state) or not self.owns(state, "before"):
            return None
        pair = self.comparison.pair
        cells = [c for c in enabled_controls(state) if c.get("item") == pair
                 and INVENTORY.fullmatch(c["path"])]
        # Multiple copies are interchangeable. Require exactly the known
        # quantity in the equipped grid, with a distinct path for each one.
        if len({c["path"] for c in cells}) != len(cells) or len(cells) != self.held.count(pair) or len(cells) < 2:
            return None
        return inventory_action(cells[0], "open_pair", pair)

    def offer(self, state):
        if (state["phase"] != "shop" or state["wave"]["number"] != self.wave
                or self.cash != state["counters"]["materials"]):
            return None
        rows = [a for a in state["ui"]["actions"] if a["id"] == self.path]
        if self.character and state["build"].get("character_id") != self.character:
            return None
        if len(rows) != 1 or not native_offer(rows[0], self.cash):
            return None
        choice = rows[0]["choice"]
        if choice["id"] != self.item or choice["price"] != self.comparison.price:
            return None
        return rows[0]

    def next_action(self, state):
        offer = self.offer(state)
        permitted = offer or (self.promotion_only and state.get("phase") == "shop"
                              and state["wave"]["number"] == self.wave
                              and state["counters"]["materials"] == self.cash
                              and state.get("build", {}).get("character_id") == "character_king")
        controls = popup(state)
        if not controls:
            if not self.cancelled and offer and self.owns(state, "merged"):
                return dict(offer, _policy_source="combine_purchase",
                            _policy_score=self.comparison.priority(self.wave))
            return None
        pair = self.comparison.pair
        merge = [c for c in controls if c["path"] in (DIALOG+"CombineButton", DIALOG+"MergeButton")
                 and c.get("item") == pair]
        if not self.cancelled and permitted and self.owns(state, "before") and len(merge) == 1:
            return inventory_action(merge[0], "combine_pair", pair)
        cancel = [c for c in controls if c["path"] == DIALOG+"CancelButton"]
        if len(cancel) == 1:
            # Combining can leave the promoted weapon selected. Close
            # its panel before we check the reserved offer a second time.
            if not self.cancelled and self.owns(state, "merged") and permitted:
                return inventory_action(cancel[0], "close_pair", cancel[0].get("item") or pair)
            return inventory_action(cancel[0], "cancel_pair", pair)
        return None

    def confirmed(self, state, role):
        cash = state["counters"]["materials"]
        if role == "open_pair":
            return bool(popup(state))
        if role == "cancel_pair":
            return not popup(state)
        if role == "combine_pair":
            return self.owns(state, "merged") and cash == self.cash
        if role == "close_pair":
            return self.owns(state, "merged") and cash == self.cash and not popup(state)
        if role == "buy":
            return self.owns(state, "bought") and cash == self.cash - self.comparison.price
        return False


def king_promotion(state, build, blocked):
    """Remove the two common pistol penalties before adding further copies.

    Compare both complete loadouts, including lost Gun range. Never open
    the inventory for another type of weapon or to sell a pistol.
    """
    pair = "weapon_pistol_1"
    if (not isinstance(build, RosterBuild) or build.character != "character_king"
            or state.get("phase") != "shop" or state["build"].get("character_id") != build.character
            or state["wave"]["number"] != build.wave or not state["build"].get("native_stats")
            or len(build.weapons) < 3 or build.weapons.count(pair) != 2 or popup(state)):
        return None
    numbers = state["ui"].get("weapon_values") or {}
    final = after_merge(build.weapons, pair)
    minimum = float("inf")
    try:
        for recovery in (.5, 1.5, 1.):
            before = evaluate(build.character, build.weapons, build.weapons, build.stats, numbers, recovery=recovery)
            after = evaluate(build.character, build.weapons, final, build.stats, numbers, recovery=recovery)
            if (after.health < before.health or before.sets["range"] - after.sets["range"] > 10
                    or any(k != "range" and after.sets[k] < v for k, v in before.sets.items())):
                return None
            minimum = min(minimum, 100 * (after.dps / before.dps - 1.))
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not 5 <= minimum < float("inf"):
        return None
    comparison = Comparison(pair, final, before, after, minimum, 0)
    plan = PairPurchase(build.wave, state["counters"]["materials"], build.weapons, "", pair, comparison)
    if plan.key not in blocked and plan.opening(state):
        return plan
    return None


def best_bundle(rows, cash):
    """All subsets of up to four visible offers. Recompute after each action.

    Each row holds its price-adjusted utility, button and optional order. Allow
    at most one weapon change before re-reading the full inventory.
    """
    best, score = (), (0., 0)
    for size in range(1, len(rows)+1):
        for subset in combinations(rows, size):
            price = sum(a["choice"]["price"] for _, a, _ in subset)
            if price > cash or sum(bool(family(a["choice"]["id"])) for _, a, _ in subset) > 1:
                continue
            benefit = sum(v for v, _, _ in subset)
            if (benefit, -price) > score:
                best, score = subset, (benefit, -price)
    return best


def bow_reservation(state, build, action, blocked):
    """Value holding an unaffordable bow for review in the next shop.

    Keep at least half its price in hand at decision time. A lock never
    authorizes opening the inventory or combining a pair. Recompute the
    plan from the new shop's controls, balance and stats after the wave.
    """
    price = action["choice"].get("price", -1)
    name = action["choice"].get("id", "")
    cash = state["counters"]["materials"]
    numbers = state["ui"].get("weapon_values")
    if (build.character != "character_hunter" or build.wave >= 19 or not numbers
            or not shop_button(action) or state.get("phase") != "shop"
            or state["build"].get("character_id") != build.character
            or not state["build"].get("native_stats") or state["wave"]["number"] != build.wave
            or action.get("enabled") or action["choice"].get("affordable") is not False
            or action["choice"].get("locked") or not cash < price <= 2*cash
            or name not in ("weapon_crossbow_3", "weapon_crossbow_4")
            or any(family(w) != "crossbow" for w in build.weapons)):
        return 0.
    best = 0.
    try:
        for comparison in compare_pairs(build, action["choice"], numbers):
            score = comparison.priority(build.wave + 1)
            if score <= best or not eligible(build, action["choice"], comparison):
                continue
            candidate = PairPurchase(build.wave, cash, build.weapons, action["id"], name, comparison)
            if candidate.key not in blocked and candidate.opening(state):
                best = score
    except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return 0.
    return best


def plan_purchase(state, build, ranked, blocked):
    numbers = state["ui"].get("weapon_values")
    if (not isinstance(build, RosterBuild) or not numbers or not state["build"].get("native_stats")
            or state.get("phase") != "shop" or state["build"].get("character_id") != build.character
            or state["wave"]["number"] != build.wave
            or build.slots != 6 or len(build.weapons) != 6 or popup(state)
            or not state["ui"].get("inventory") or len(ranked) > 4):
        return None
    cash = state["counters"]["materials"]
    rows = []
    for value, action in ranked:
        # Full slots still show live Buy controls. Never combine for a
        # disabled one, even if the old price remains affordable.
        if not native_offer(action, cash):
            continue
        choice = action["choice"]
        if value > 0:
            rows.append((value, action, None))
            continue
        if not family(choice["id"]):
            continue
        try:
            comparisons = list(compare_pairs(build, choice, numbers))
        except (IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
            # Missing weapon, scale or set data invalidates this option.
            continue
        for comparison in sorted(comparisons, key=lambda x: -x.conservative_gain):
            priority = comparison.priority(build.wave)
            if not priority or not eligible(build, choice, comparison):
                continue
            plan = PairPurchase(build.wave, cash, build.weapons, action["id"], choice["id"], comparison,
                                character=build.character)
            if plan.key not in blocked and plan.opening(state):
                rows.append((priority, action, plan))
                break
    if any(plan for _, _, plan in rows):
        return next((plan for _, _, plan in best_bundle(rows, cash) if plan is not None), None)
    return None

