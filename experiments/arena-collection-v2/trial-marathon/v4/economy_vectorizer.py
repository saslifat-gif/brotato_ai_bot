"""Opt-in economy curriculum. Keep the checkpoint observation layout unchanged."""
import math
from brotato_ai.control.hazards import _escape_forecast
from v4.combat_policy import (
    HierarchicalCombatVectorizer, OBJECTIVE_LOOT,
    ACTION_VECTORS, MoveAction, _xy, _number, _risk_vector,
)



def hp(state):
    player = state['player']
    return player['health'] / max(1, player['max_health'])


class EconomyVectorizer(HierarchicalCombatVectorizer):
    def _macro(self, state):
        base = super()._macro(state)
        # Retain healing, evasion (including bosses), and other non-loot objectives.
        if not base[OBJECTIVE_LOOT]:
            return base
        player = state['player']
        health = hp(state)
        px, py = _xy(player['position'])
        arena = state.get('arena') or {}
        width, height = arena.get('width', 1920), arena.get('height', 1080)
        items = state.get('pickups') or []
        def material(p):
            return p.get('kind') == 'material' or _number(p.get('material_value')) > 0
        if not any(material(p) for p in items):
            return base
        def fallback():
            # Recompute without money targets, retaining food and crates.
            return super(EconomyVectorizer, self)._macro(
                dict(state, pickups=[p for p in items if not material(p)]))
        if health < .4 or not width or not height:
            return fallback()
        paths = state.get('projectile_paths') or {}
        keys = ('action_risk', 'enemy_action_risk', 'boundary_action_risk')
        if any(len(paths.get(k) or []) < len(MoveAction) for k in keys):
            return fallback()
        danger = sum(_risk_vector(paths, k) for k in keys)
        speed = max(150., _number((state.get('combat') or {}).get('move_speed'), 300.))
        radius = max(18., _number(player.get('radius'), 28.))
        danger += _escape_forecast(state.get('enemies') or [], px, py, speed,
                                   radius, width, height)
        wave = state['wave']['number']
        budget = (.30 if health > .75 else .12) * max(.5, min(1., (25-wave)/12))
        targets = []
        for p in items:
            if not material(p) or not p.get('position'):
                continue
            x, y = _xy(p['position'])
            dx, dy = x-px, y-py
            distance = math.hypot(dx, dy)
            if not 0 < distance <= speed * 1.25:
                continue
            action = max((a for a in MoveAction if a != MoveAction.IDLE),
                         key=lambda a: dx*ACTION_VECTORS[a][0]+dy*ACTION_VECTORS[a][1])
            risk = float(danger[int(action)])
            if math.isfinite(risk) and risk <= budget:
                targets.append((dx, dy, distance, risk, min(5., max(1., _number(p.get('material_value'))))))
        if not targets:
            return fallback()
        def score(t):
            x, y, distance, risk, value = t
            nearby = sum(p[4] for p in targets if (p[0]-x)**2+(p[1]-y)**2 <= 85**2)
            return (.5*value + .5*nearby) / (1 + distance/160) * (1 - .65*risk/budget)
        dx, dy, _, risk, _ = max(targets, key=score)
        base[-3:] = (max(-1,min(1,dx/width)), max(-1,min(1,dy/height)),
                     (.8 if health > .75 else .5) * (1 - risk))
        return base
