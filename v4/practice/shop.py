"""SMG shopping and menu confirmation for both practice and scored runs."""

import json
import time

from v4.protocol import ui_action_message
from v4.ui_automation import AutoUiController, UiAutomationResult, available_actions

from .planner import dps, plans, rate
from .routing import retry_action


def stat_key(name):
    n = 5381
    for c in name:
        n = (n * 33 + ord(c)) & 0xFFFFFFFF
    return str(n)


DAMAGE_STATS = [
    "stat_attack_speed",
    "stat_ranged_damage",
    "stat_percent_damage",
    "stat_crit_chance",
]
TRACKED = DAMAGE_STATS + ["stat_speed", "stat_armor", "stat_pickup_range"]


def snapshot(run):
    try:
        data = json.loads(run.read_text(encoding="utf8"))["current_run_state"]
        pl = data["players_data"][0]
        return (
            data["current_wave"],
            pl["gold"],
            tuple(pl["effects"].get(stat_key(k), 0) for k in TRACKED),
            data["free_rerolls"][0],
            data["paid_reroll_count"][0],
        )
    except (OSError, KeyError, IndexError, ValueError, TypeError):
        return None


def delta(c):
    return tuple(
        sum(
            e.get("value", 0)
            for e in c.get("effects", [])
            if e.get("key") == k and not e.get("custom_key")
        )
        for k in TRACKED
    )


def signature(s):
    return (
        s["phase"],
        s["counters"]["materials"],
        tuple(x.get("id") for k in ("items", "weapons") for x in s.get("build", {}).get(k, [])),
        tuple(
            (x["id"], (x.get("choice") or {}).get("id"))
            for x in s["ui"]["actions"]
            if x["name"] != "BanButton"
        ),
    )


class SmgShop(AutoUiController):
    full_restart = True

    def __init__(self, save_path=None, decision_log_path=None):
        super().__init__(build_profile="ranged_sustain", decision_log_path=decision_log_path)
        self.save_path = save_path

        self.values = (0, 0, 0, 0, 5, 0, 0)

    def decide(self, state):
        wave = state["wave"]["number"]
        budget = state["counters"]["materials"]
        guns = tuple(
            int(x["id"][-1])
            for x in state.get("build", {}).get("weapons", [])
            if x["id"].startswith("weapon_smg_")
        )
        if not guns or state["phase"] not in ("upgrade", "shop"):
            return self.choose(state)
        snap = snapshot(self.save_path) if self.save_path else None
        if snap and snap[0] == wave and snap[1] == budget and state["phase"] == "shop":
            self.values = snap[2]
        speed, armor, _ = self.values[4:]
        base = dps(guns, self.values[:4])

        def eligible(choice):
            v, a, _ = delta(choice)[4:]
            return (
                armor + a >= min(0, armor)
                and speed + v >= min(speed, 20)
                and choice.get("id") != "item_shackles"
            )

        def utility(choice):
            v, a, r = delta(choice)[4:]
            movement = min(20, speed + v) - min(20, speed)
            defense = min(2, armor + a) - min(2, armor)
            return (
                0.037 * movement
                + 0.035 * defense
                + 0.0015 * r
                + (
                    0.05
                    if choice.get("id")
                    in ("item_baby_gecko", "item_alien_tongue", "item_bag", "item_dangerous_bunny")
                    else 0
                )
            )

        if state["phase"] == "upgrade":
            choices = [
                a for a in available_actions(state, "upgrade_choice") if eligible(a["choice"])
            ]

            def score(a):
                choice = a["choice"]
                return (
                    dps(guns, tuple(x + y for x, y in zip(self.values, delta(choice)))[:4]) / base
                    - 1
                    + utility(choice)
                )

            best = max(choices, key=score, default=None)
            if best and score(best) > 0:
                return dict(best, _policy_source="mobility_upgrade")
            return self.choose(state)
        self._enter_shop(state)
        purchases = {}
        for a in available_actions(state, "buy"):
            choice = a.get("choice") or {}
            if (
                a["name"] != "BuyButton"
                or not choice.get("affordable")
                or not 0 <= choice.get("price", -1) <= budget
                or not eligible(choice)
            ):
                continue
            item_id = choice["id"]
            if item_id.startswith("weapon_smg_") or (
                item_id.startswith("item_") and (utility(choice) > 0 or max(delta(choice)[:4]) > 0)
            ):
                purchases[item_id] = a
        offers = tuple(
            (item_id, a["choice"]["price"], *delta(a["choice"])[:4])
            for item_id, a in purchases.items()
        )

        def value(basket):
            bonus = sum(utility(purchases[item_id]["choice"]) for item_id in basket[3])
            merges = sum(item_id.startswith("weapon_smg_") for item_id in basket[3])
            return (
                len(basket[0]),
                dps(basket[0], basket[1]) / base
                + bonus
                + 0.085 * merges
                - 0.025 * (budget - basket[2]) / max(1, budget),
                basket[2],
            )

        plan = max(plans(guns, self.values[:4], budget, offers), key=value)
        if plan[-1]:
            name = next(
                (item_id for item_id in plan[-1] if item_id.startswith("weapon_")), plan[-1][0]
            )
            return dict(
                purchases[name], _policy_source="mobility_basket", _policy_score=value(plan)[1]
            )
        roll = available_actions(state, "reroll")
        free, paid = (
            (snap[3], snap[4]) if snap and snap[:2] == (wave, budget) else (0, self._shop_rerolls)
        )
        fee = rate(wave, paid, free=free)
        if (
            roll
            and self._shop_rerolls < 7
            and (
                free
                or (budget >= fee + max(15, 3 * wave) and (len(guns) < 6 or fee <= budget * 0.16))
            )
        ):
            return dict(roll[0], _policy_source="bounded_refresh")
        return next(iter(available_actions(state, "next_wave")), None)

    def advance(self, server, state, sequence, timeout_sec, *, allow_restart=False):
        observed = []
        sent = []
        confirmed = []
        pending = None
        start = time.monotonic()
        last = 0
        fail = 0
        while state["phase"] != "combat":
            if time.monotonic() - start > 75:
                raise TimeoutError(state["phase"])
            if state["phase"] in ("victory", "game_over"):
                if not allow_restart:
                    break
                state = dict(state, phase="game_over")
            now = time.monotonic()
            if pending and now - last > 0.19:
                role, sig, a = pending
                sig2 = signature(state)
                changed = sig2 != sig
                if role == "buy":
                    changed = sig[1] > sig2[1] and sig[2] != sig2[2]
                if role == "reroll":
                    changed = sig[3] != sig2[3]
                if changed:
                    confirmed.append(role)
                    pending = None
                    fail = 0
                    if role in ("upgrade_choice", "take_item", "buy"):
                        self.values = tuple(
                            x + y for x, y in zip(self.values, delta(a.get("choice") or {}))
                        )
                    print("confirmed", role, sig[1], sig2[1])
                elif now - last > 1.1:
                    pending = None
                    fail += 1
                    print("unconfirmed", role, fail)
            if not pending and now - last > 0.19:
                if fail >= 2 and state["phase"] == "shop":
                    a = next(iter(available_actions(state, "next_wave")), None)
                else:
                    a = self.decide(state)
                if a:
                    role = a["role"]
                    sequence += 1
                    server.send(ui_action_message(str(a["id"]), sequence), timeout_sec=5)
                    self.mark_sent(state, a)
                    sent.append(role)
                    last = time.monotonic()
                    pending = (role, signature(state), a)
                    print(
                        "sent",
                        state["wave"]["number"],
                        role,
                        a.get("choice", {}).get("id", a["name"]),
                        state["counters"]["materials"],
                    )
            state = server.wait_for_state(timeout_sec=10, after_tick=state["tick"])
            observed.append(state)
        return UiAutomationResult(state, sequence, observed, sent, confirmed)


class PracticeShop(SmgShop):
    retries = 0
    _retry_id = None

    def reset_episode(self):
        super().reset_episode()
        self._retry_id = None

    def decide(self, s):
        # Confirm can disable before the old dialog leaves the screen.
        # Suppress the full-run Cancel fallback during that transition.
        if (
            s.get("phase") == "game_over"
            and self._retry_id
            and any(
                a.get("id") == self._retry_id and not a.get("enabled")
                for a in s.get("ui", {}).get("actions", ())
            )
        ):
            return None
        action = retry_action(s)
        if action is not None:
            self._retry_id = action["id"] if action["name"] == "ConfirmButton" else None
            self.retries += 1
            print("Retry wave", s["wave"]["number"], action["name"], self.retries, flush=True)
            return action
        return super().decide(s)
