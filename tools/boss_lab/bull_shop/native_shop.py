"""Bull shop for offline play. Only synthetic menu states go to choose_trade."""

from collections import Counter
from pathlib import Path
import sys, json, random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from v4.d5_menu import D5Menu, slot, reroll_fee
from brotato_ai.domain.bull import shop_hit

BULL = "character_bull"


def price(base, wave, modifier=0):
    return max(1, ((10 + wave) * base + 10 * wave) * max(10, 100 + modifier) // 1000)


def stats_of(items):
    s = Counter()
    for c in items:
        for e in c["effects"]:
            if e.get("custom_key") or e.get("stat_scaled") or not e.get("key"):
                continue
            v = e.get("value")
            if type(v) in (int, float):
                s[e["key"].removeprefix("stat_")] += v
    return s


def pool_from_logs(folders):
    """Extract offers only. No chosen actions, wallets, scores, builds or results."""
    out = {"shop": [], "upgrade": [], "item_found": [], "sources": []}
    for folder in folders:
        if not (folder / "verified.json").is_file():
            raise ValueError("Require a completed verified log")
        cfg = json.loads((folder / "settings.json").read_bytes())
        if cfg["character"] != BULL:
            raise ValueError("Only Bull observations")
        out["sources"].append(folder.name)
        prev = None
        for line in (folder / "shop.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            phase, w = r["phase"], r["wave"]["number"]
            choices = []
            for a in r["actions"]:
                if a["name"] not in ("BuyButton", "ChooseButton", "TakeButton"):
                    continue
                c = a.get("choice")
                if not c or c.get("locked") or c["category"] not in ("upgrade", "item"):
                    continue
                if phase == "shop" and c["price"] != price(
                    c["base_value"], w, stats_of(r["build"]["items"])["items_price"]
                ):
                    continue  # exclude older carried offers
                choices.append(
                    {
                        k: c[k]
                        for k in (
                            "id",
                            "tier",
                            "category",
                            "effects",
                            "base_value",
                            "base_id",
                            "tags",
                        )
                    }
                )
            ids = {c["id"] for c in choices}
            if choices and (
                not prev or prev[:2] != (w, phase) or not ids.issubset(prev[2])
            ):
                out[phase].append([w, choices])
            prev = w, phase, ids
    return out


class OfflineMenu(D5Menu):
    def __init__(self, danger):
        super().__init__(
            None, HERE, character=BULL, new_profile=True, difficulty=danger
        )
        self.free = self.paid = 0
        self.decision_log_path = None

    def sync(self, wave, cash):
        # No reading a native save, UI, future action or bridge.
        return dict(free=self.free, paid=self.paid, stats=self.stats.copy(), gold=cash)

    def decide(self, w, phase, cash, build, actions, stats):
        self.stats = Counter(stats)
        self.hp = max(1, self.stats["max_hp"])
        state = dict(
            phase=phase,
            wave={"number": w},
            counters={"materials": cash},
            build=build,
            ui={"actions": actions, "inventory": []},
        )
        act = self.choose_trade(state)
        if not act or not act.get("enabled") or act.get("name") == "BanButton":
            raise RuntimeError((phase, w, "illegal or missing action", act))
        if act["role"] == "lock":
            self.locks.add((w, slot(act["id"]), act["_target"]))
        if act["role"] == "upgrade_choice":
            self.upgrade_rolls = 0
        if act["role"] == "reroll":
            if phase == "shop":
                self._shop_rerolls += 1
            else:
                self.upgrade_rolls += 1
        return act


def action(role, name, cell=0, **kw):
    return (
        dict(
            id=f"/Arena/{cell}/"
            + ("TopButtonsContainer/" if role == "lock" else "PanelContainer/")
            + name,
            role=role,
            name=name,
            enabled=True,
            pressed=False,
            cell=cell,
        )
        | kw
    )


def metrics(b):
    return dict(
        blast=shop_hit(b.stats, b.items["item_power_generator"]),
        radius=round(220 * (1 + b.stats["explosion_size"] / 100)),
        regen=b.stats["hp_regeneration"],
    )


class Shop:
    def __init__(self, pool, danger):
        self.pool = pool
        self.menu = OfflineMenu(danger)
        self.owned = []
        self.held = []
        self.periodic = Counter()
        self.unsupported = Counter()
        self.events = []

    def grant(self, b, c):
        b.stats.update(stats_of([c]))
        b.stats["max_hp"] = max(1, b.stats["max_hp"])
        if c["category"] == "item":
            self.owned.append(c)
            b.items[c["id"]] += 1
        for e in c["effects"]:
            if e.get("custom_key") == "stats_end_of_wave" and e["key"].startswith(
                "stat_"
            ):
                self.periodic[e["key"][5:]] += e["value"]
            elif (e.get("custom_key") or e.get("stat_scaled") or not e["key"]) and c[
                "id"
            ] != "item_power_generator":
                self.unsupported[c["id"]] += 1

    def visit(self, b, w, seed, levels, crates):
        rng = random.Random(seed * 100 + w)
        menu = self.menu
        log = []
        b.stats.update(self.periodic)

        def choose(phase, actions):
            view = dict(
                character_id=BULL,
                items=[{"id": BULL, "effects": []}] + self.owned,
                stats={"stat_" + k: v for k, v in b.stats.items()},
                weapons=[],
                native_stats=False,
            )
            return menu.decide(w, phase, b.cash, view, actions, b.stats)

        def commit(a, c=None, cost=0):
            if cost > b.cash:
                raise ValueError("Overspend")
            b.cash -= cost
            name = a["role"] + (":" + c["id"] if c else "")
            log.append(name)
            self.events.append((w, name, cost, b.cash))

        def draw(phase):
            # Sample from nearby-wave screens with a separate deterministic RNG.
            pool = self.pool[phase]
            near = [cards for n, cards in pool if abs(n - w) <= 1]
            if not near:
                dist = min(abs(n - w) for n, _ in pool)
                near = [cards for n, cards in pool if abs(n - w) == dist]
            return rng.choice(near)

        for _ in range(crates):
            c = draw("item_found")[0]
            a = choose(
                "item_found",
                [
                    action("take_item", "TakeButton", choice=c),
                    action("recycle_item", "DiscardButton", choice=c),
                ],
            )
            if a["role"] == "take_item":
                self.grant(b, c)
                commit(a, c)
            else:
                commit(a, c, -recycle(c, w, b.stats))
        upgrade_paid = 0
        for _ in range(levels):
            while True:
                cards = draw("upgrade")
                offers = [
                    action("upgrade_choice", "ChooseButton", i, choice=c)
                    for i, c in enumerate(cards)
                ]
                fee = reroll_fee(w, upgrade_paid)
                offers.append(action("reroll", "RerollButton", enabled=b.cash >= fee))
                a = choose("upgrade", offers)
                if a["role"] == "upgrade_choice":
                    self.grant(b, a["choice"])
                    commit(a, a["choice"])
                    break
                commit(a, cost=fee)
                upgrade_paid += 1

        menu.paid = 0
        menu.free = b.stats["free_rerolls"]
        # Freeze the offer wave, but apply any coupons acquired later.
        page = [dict(c, locked=True) for c in self.held]

        def fill():
            ids = {c["id"] for c in page if c}
            for _ in range(16):
                for c in draw("shop"):
                    if len(page) == 4:
                        return
                    if c["id"] not in ids:
                        page.append(dict(c, locked=False, offer_wave=w))
                        ids.add(c["id"])
                if len(page) == 4:
                    return

        fill()
        for _ in range(100):
            fee = reroll_fee(w, menu.paid, menu.free, b.stats["reroll_price_reduction"])
            buttons = [
                action(
                    "reroll",
                    "RerollButton",
                    enabled=b.cash >= fee
                    and any(not c or not c["locked"] for c in page),
                )
            ]
            for i, c in enumerate(page):
                if not c:
                    continue
                c["price"] = price(
                    c["base_value"], c["offer_wave"], b.stats["items_price"]
                )
                c["affordable"] = c["price"] <= b.cash
                buttons.extend(
                    [
                        action(
                            "buy", "BuyButton", i, choice=c, enabled=c["affordable"]
                        ),
                        action("lock", "LockButton", i, pressed=c["locked"]),
                    ]
                )
            buttons.append(action("next_wave", "GoButton"))
            a = choose("shop", buttons)
            i, role = a["cell"], a["role"]
            if role == "next_wave":
                commit(a)
                self.held = [c for c in page if c and c["locked"]]
                return " ".join(log)
            if role == "buy":
                c = page[i]
                commit(a, c, c["price"])
                self.grant(b, c)
                menu.free += stats_of([c])["free_rerolls"]
                page[i] = None
            elif role == "lock":
                page[i]["locked"] = not page[i]["locked"]
                commit(a, page[i])
            elif role == "reroll":
                commit(a, cost=fee)
                if menu.free:
                    menu.free -= 1
                else:
                    menu.paid += 1
                page = [c for c in page if c and c["locked"]]
                fill()
            else:
                raise ValueError(role)
        raise RuntimeError("Shop did not terminate")


def recycle(c, w, stats):
    return (
        price(c["base_value"], w, stats["items_price"])
        * max(0, 25 + stats["recycling_gains"])
        // 100
    )
