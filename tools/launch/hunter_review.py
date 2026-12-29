"""Single-refresh indifference prices for Hunter on a recorded shop page.

Compare one visible stat item, saving, and paying one fee to search for
one named stat item. Hold gear, crit targets and firing uptime fixed. Ignore
on-hit effects, defense, later purchases, locks and additional refreshes.
The target is a hypothetical success scenario. Its presence in any later
log supplies its stat line and price, never a probability of finding it.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import log
from pathlib import Path

from brotato_ai.ui.loadout_math import evaluate, stat_gain
from brotato_ai.ui.smg_survival import stat_changes
from tools.launch.stack_review import records

HUNTER = "character_hunter"


def threshold(cash, fee, instant_price, instant_gain, target_price, target_gain,
              *, value, interest=0):
    """Log-DPS points per material, with one payment at wave start.

    Give up interest on the fee in both outcomes. Charge only the
    incremental lost interest on the purchase when the search succeeds.
    """
    if min(cash, fee, instant_price, target_price, value, interest) < 0:
        raise ValueError("Prices, interest and balance must be nonnegative")
    if cash < instant_price or cash < fee + target_price:
        raise ValueError("Each alternative must be affordable on this page")

    def wallet(spent):
        kept = cash - spent
        return kept + kept * interest // 100

    immediate = max(0., instant_gain - value * (wallet(0) - wallet(instant_price)))
    search = value * (wallet(0) - wallet(fee))
    net = target_gain - value * (wallet(fee) - wallet(fee + target_price))
    probability = (immediate + search) / net if net > 0 else None
    return dict(save_or_buy=immediate, fee_cost=search, target_surplus=net, required=probability)


def gain(build, item, numbers, recovery):
    gear = tuple(k["id"] for k in build["weapons"])
    if build["character_id"] != HUNTER or not gear or not all(
            name.startswith("weapon_crossbow_") for name in gear):
        raise ValueError("Expected Hunter with crossbows")
    if not item["id"].startswith("item_") or not stat_changes(item):
        raise ValueError("Expected a stat item")
    base = Counter({k.removeprefix("stat_"): v for k, v in build["stats"].items()})
    other = base.copy()
    other.update(stat_gain(HUNTER, stat_changes(item)))
    before, after = (evaluate(HUNTER, gear, gear, stats, numbers, recovery=recovery)
                     for stats in (base, other))
    return 100 * log(after.dps / before.dps)


def offer(page, name, *, visible=False):
    for action in page["actions"]:
        item = action.get("choice")
        if (action["name"] == "BuyButton" and item and item["id"] == name
                and (not visible or action["enabled"])):
            return item
    return None


def compare(pages, target_pages, numbers, *, index, fee, immediate, target,
            value, target_price=None, interest=0):
    page = pages[index]
    now = offer(page, immediate, visible=True)
    success = next((a for p in target_pages if (a := offer(p, target))), None)
    if not now or not success:
        raise ValueError("Missing current or hypothetical offer")
    if not any(a["role"] == "reroll" and a["enabled"] for a in page["actions"]):
        raise ValueError("No refresh action on this page")
    cash = page["counters"]["materials"]
    price = success["price"] if target_price is None else target_price
    for frames in (2, 12):
        delta = [gain(page["build"], choice, numbers, frames/2) for choice in (now, success)]
        result = threshold(cash, fee, now["price"], delta[0], price, delta[1],
                           value=value, interest=interest)
        yield dict(recovery_frames=frames, cash=cash, immediate_price=now["price"],
                   target_price=price, immediate_gain=delta[0], target_gain=delta[1], **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match", type=Path)
    p.add_argument("--wave", type=int, required=True)
    p.add_argument("--page", type=int, default=0, help="Zero-based shop action index within wave")
    p.add_argument("--fee", type=int, required=True)
    p.add_argument("--immediate", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--target-wave", type=int)
    p.add_argument("--target-price", type=int, help="Override recorded price for a hypothetical offer")
    p.add_argument("--interest", type=int, default=0, help="One-wave interest scenario in percent")
    p.add_argument("--value", type=float, help="Log-DPS points per material")
    p.add_argument("--weapons", type=Path, default=Path("models/live-linux/weapon-values.json"))
    a = p.parse_args()
    rows = [r for r in records(a.match, "shop") if r["phase"] == "shop"]

    def pages(wave):
        return [r for r in rows if r["wave"]["number"] == wave]

    value = .20 / (1 + .13*a.wave) if a.value is None else a.value
    for row in compare(pages(a.wave), pages(a.target_wave or a.wave),
                       json.loads(a.weapons.read_text()), index=a.page, fee=a.fee,
                       immediate=a.immediate, target=a.target, value=value,
                       target_price=a.target_price, interest=a.interest):
        print(json.dumps(dict(value=value, **row)))


if __name__ == "__main__":
    main()
