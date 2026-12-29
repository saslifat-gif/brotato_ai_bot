"""Streamer balance decisions in whole materials and one-second payments."""
from __future__ import annotations

from math import ceil

FULL_BALANCE = 834  # ceil(25 / .03)


def credit(cash):
    return min(25, max(1, cash * 3 // 100))


def payout(cash, seconds):
    """Income alone, without pickups or purchases between payments."""
    start = cash
    for _ in range(seconds):
        cash += credit(cash)
    return cash - start


def withstands_three(hp, armor, wave):
    """Estimate an uninterrupted burst without credit for dodge or healing.

    At 12 armor the wave 11 Rhino dealt 9 on all three contacts.
    Wave + 5 is a local raw-damage proxy, not a bound for other attacks.
    """
    mitigation = armor / (15 + abs(armor))
    return hp > 3 * ceil((wave + 5) * (1 - mitigation))


def permits_spend(entry, balance, *, incoming, structure, rescues):
    """Trade some interest for a structure or a three-contact HP margin.

    Hold the budget fixed to shop entry. A second purchase cannot ratchet
    the floor down. Compare three credits with four before a dangerous
    wave, four with five when building the first set of turrets. The extra
    stationary second is a break-even test, not guaranteed income.
    """
    if balance < 0 or balance >= entry:
        return False
    if incoming and rescues:
        return payout(balance, 4) >= payout(entry, 3)
    if structure and entry >= FULL_BALANCE:
        # A promotion for 191 at 1017 leaves 826, then 850 after a
        # single credit. A regular wave can need the firepower too.
        # No credit for kills, pickups or unobserved stationary time.
        return balance + credit(balance) >= FULL_BALANCE
    if structure and entry < FULL_BALANCE:
        return payout(balance, 5) >= payout(entry, 4)
    return False


def permits_search(entry, cash, fee, wave, rolls):
    """Look for an early tower while keeping its estimated price available.

    At shops 5, 8 and 11 a fresh turret cost 24, 31 and 38. Budget
    conservatively for it and limit total search costs to two credits.
    Every payment comes from the same initial budget. A failed search
    cannot reset the comparison by lowering the wallet.
    """
    if not (5 <= wave <= 10 and 0 <= rolls < 2 and 0 < cash <= entry < FULL_BALANCE
            and 0 <= fee <= cash and entry - cash + fee <= 2*credit(entry)):
        return False
    turret_cost = ceil(13 + 2.3*wave)
    return permits_spend(entry, cash-fee-turret_cost, incoming=False, structure=True, rescues=False)
