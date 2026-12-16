"""Opt-in economy curriculum. Keep the checkpoint observation layout unchanged."""

import math

from brotato_ai.control.hazards import _escape_forecast
from v4.combat_policy import (
    ACTION_VECTORS,
    OBJECTIVE_LOOT,
    HierarchicalCombatVectorizer,
    MoveAction,
    _number,
    _risk_vector,
    _xy,
)
from v4.reward import ApiRewardEngine


def hp(state):
    player = state["player"]
    return player["health"] / max(1, player["max_health"])


class EconomyReward(ApiRewardEngine):
    def step(self, state, *, dense_scale=1.0):
        prev = self.previous
        total = super().step(state, dense_scale=dense_scale)
        if not prev or prev.get("phase") != "combat" or state.get("phase") != "combat":
            return total
        wave = state["wave"]["number"]
        if prev["wave"]["number"] != wave or state.get("dead") or state.get("victory"):
            return total
        health = min(hp(prev), hp(state))
        early = max(0, min(1, (16 - wave) / 10))
        factor = 1 if health < 0.4 else 1 + early * (1 if health > 0.75 else 0.5)
        bonus = self.last_components["materials"] * (factor - 1)
        self.last_components["materials"] += bonus
        return total + bonus


class EconomyVectorizer(HierarchicalCombatVectorizer):
    def _macro(self, state):
        base = super()._macro(state)
        # Retain healing, evasion (including bosses), and other non-loot objectives.
        if not base[OBJECTIVE_LOOT]:
            return base
        player = state["player"]
        health = hp(state)
        px, py = _xy(player["position"])
        arena = state.get("arena") or {}
        width, height = arena.get("width", 1920), arena.get("height", 1080)
        items = state.get("pickups") or []

        def material(p):
            return p.get("kind") == "material" or _number(p.get("material_value")) > 0

        if not any(material(p) for p in items):
            return base

        def fallback():
            # Recompute without money targets, retaining food and crates.
            return super(EconomyVectorizer, self)._macro(
                dict(state, pickups=[p for p in items if not material(p)])
            )

        if health < 0.4 or not width or not height:
            return fallback()
        paths = state.get("projectile_paths") or {}
        keys = ("action_risk", "enemy_action_risk", "boundary_action_risk")
        if any(len(paths.get(k) or []) < len(MoveAction) for k in keys):
            return fallback()
        danger = sum(_risk_vector(paths, k) for k in keys)
        speed = max(150.0, _number((state.get("combat") or {}).get("move_speed"), 300.0))
        radius = max(18.0, _number(player.get("radius"), 28.0))
        danger += _escape_forecast(state.get("enemies") or [], px, py, speed, radius, width, height)
        wave = state["wave"]["number"]
        budget = (0.30 if health > 0.75 else 0.12) * max(0.5, min(1.0, (25 - wave) / 12))
        targets = []
        for p in items:
            if not material(p) or not p.get("position"):
                continue
            x, y = _xy(p["position"])
            dx, dy = x - px, y - py
            distance = math.hypot(dx, dy)
            if not 0 < distance <= speed * 1.25:
                continue
            action = max(
                (a for a in MoveAction if a != MoveAction.IDLE),
                key=lambda a: dx * ACTION_VECTORS[a][0] + dy * ACTION_VECTORS[a][1],
            )
            risk = float(danger[int(action)])
            if math.isfinite(risk) and risk <= budget:
                targets.append(
                    (dx, dy, distance, risk, min(5.0, max(1.0, _number(p.get("material_value")))))
                )
        if not targets:
            return fallback()

        def score(t):
            x, y, distance, risk, value = t
            nearby = sum(p[4] for p in targets if (p[0] - x) ** 2 + (p[1] - y) ** 2 <= 85**2)
            return (0.5 * value + 0.5 * nearby) / (1 + distance / 160) * (1 - 0.65 * risk / budget)

        dx, dy, _, risk, _ = max(targets, key=score)
        base[-3:] = (
            max(-1, min(1, dx / width)),
            max(-1, min(1, dy / height)),
            (0.8 if health > 0.75 else 0.5) * (1 - risk),
        )
        return base
