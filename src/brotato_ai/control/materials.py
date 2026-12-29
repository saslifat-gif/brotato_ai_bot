"""Bounded attraction toward nearby materials, using existing hazard estimates."""
import math
from collections.abc import Mapping

from brotato_ai.domain.actions import ACTION_VECTORS


def material_progress(payload):
    player = payload.get('player', {})
    if payload.get('phase') != 'combat' or payload.get('dead') or payload.get('victory'):
        return {}
    if float(player.get('health', 0)) / max(1., float(player.get('max_health', 1))) < .35:
        return {}  # Leave low-health healing/escape decisions alone.
    position = player.get('position', {})
    px, py = float(position.get('x', 0)), float(position.get('y', 0))
    from brotato_ai.control.native_separation import coin_rows
    native_coins = coin_rows(payload, False)
    targets = []
    for item in payload.get('pickups', []):
        if not isinstance(item, Mapping):
            continue
        if item.get('category', item.get('kind')) != 'material':
            continue
        pos = item.get('position', {})
        dx, dy = float(pos.get('x', 0)) - px, float(pos.get('y', 0)) - py
        distance = math.hypot(dx, dy)
        if not 12 < distance <= 450:
            continue
        value = max(1., min(10., float(item.get('material_value', 1))))
        targets.append((distance, dx, dy, math.sqrt(value), native_coins[(float(pos.get('x',0)),float(pos.get('y',0)))][1:] if native_coins is not None else None))
    targets.sort(key=lambda t:t[:4])
    targets = targets[:24]
    if not targets:
        return {}
    scores = {}
    for action, (ax, ay) in ACTION_VECTORS.items():
        scores[int(action)] = sum(
            weight * (progress[int(action)] if progress is not None else
                      (distance - math.hypot(dx - 60 * ax, dy - 60 * ay)) / 60)
            / (1 + distance / 150)
            for distance, dx, dy, weight, progress in targets
        )
    scale = max(1., max(abs(s) for s in scores.values()))
    return {a: s / scale for a, s in scores.items()}


def prefer_materials(payload, risks, current):
    progress = material_progress(payload)
    if not progress:
        return current
    base = risks[current]
    candidates = [a for a, risk in risks.items()
                  if risk.total <= min(.20, base.total + .03)
                  and risk.enemy_total <= base.enemy_total + .02
                  and risk.projectile_total <= base.projectile_total + .02
                  and risk.indicator <= base.indicator + .02
                  and risk.boundary_total <= base.boundary_total + .02]
    if not candidates:
        return current
    best = max(candidates, key=lambda a: (progress[a], a == current, -a))
    return best if progress[best] > max(0., progress[current]) + .15 else current


class MaterialTargetTracker:
    """Keep one reachable material target; reconsider it if its safe lane closes."""

    def __init__(self):
        self.search_radius = 650.
        from brotato_ai.control.kill_forecast import KillForecast
        self.forecast = KillForecast()
        self.target = None

    def reset(self):
        self.target = None
        self.forecast.reset()

    def apply(self, payload, risks, current, *, recovery=False, blocked=()):
        from brotato_ai.control.hazards import enemy_separation_diagnostics

        player = payload.get("player", {})
        if (payload.get("phase") != "combat" or payload.get("dead")
                or payload.get("victory")
                or float(player.get("health", 0)) / max(1., float(player.get("max_health", 1))) < .35):
            self.reset()
            return current
        geometry_payload, risks = self.forecast.update(payload, risks)
        base = risks[current]
        candidates = [a for a, risk in risks.items()
                      if a not in blocked and risk.total <= min(.85, base.total + .55)
                      and risk.total - risk.ranged_spacing <= .20
                      and risk.enemy + risk.enemy_path <= base.enemy + base.enemy_path + .02
                      and risk.projectile_total <= base.projectile_total + .02
                      and risk.indicator <= base.indicator + .02
                      and risk.boundary_total <= base.boundary_total + .02]
        if recovery:
            reference = enemy_separation_diagnostics(geometry_payload, current)
            if reference["active"]:
                allowed = []
                for action in candidates:
                    geometry = enemy_separation_diagnostics(geometry_payload, action)
                    if ((geometry["predicted_distance"] >= reference["predicted_distance"]
                             and geometry["radial_dot"] >= reference["radial_dot"])
                            or (geometry["predicted_distance"] >= geometry["target_distance"] * 1.15
                                and geometry["radial_dot"] >= -.05)):
                        allowed.append(action)
                candidates = allowed
        position = player.get("position", {})
        px, py = float(position.get("x", 0)), float(position.get("y", 0))
        from brotato_ai.control.native_separation import coin_rows
        native_coins = coin_rows(payload, True)
        targets = []
        lanes = [0.] * 9
        for item in payload.get("pickups", []):
            if not isinstance(item, Mapping) or item.get("category", item.get("kind")) != "material":
                continue
            pos = item.get("position", {})
            x, y = float(pos.get("x", 0)), float(pos.get("y", 0))
            dx, dy = x - px, y - py
            distance = math.hypot(dx, dy)
            if not 12 < distance <= self.search_radius:
                continue
            # Shorten the lookahead near a coin so we do not steer around it.
            step = min(60., distance)
            progress = (dict(enumerate(native_coins[(x,y)][1:])) if native_coins is not None
                        else {int(a): (distance - math.hypot(dx-step*ax, dy-step*ay))/step
                              for a, (ax, ay) in ACTION_VECTORS.items()})
            if not candidates:
                continue
            best = max(candidates, key=lambda a: (progress[a], a == current, -a))
            if progress[best] <= .10:
                continue
            retained = self.target is not None and math.hypot(x-self.target[0], y-self.target[1]) <= 24
            value = math.sqrt(max(1., min(10., float(item.get("material_value", 1)))))
            if distance <= 340 and progress[best] > .82:
                lanes[best] += value / (distance + 60)
            targets.append((retained, value/(distance+60), -distance, x, y, best, progress))
        if not targets:
            self.target = None
            return current
        # Between equally safe headings, prefer a line of several reachable
        # materials to a slightly closer isolated drop. Hold the chosen
        # target until collected, so competing piles don't cause jitter.
        def priority(t):
            retained, weight, distance, _, _, action, _ = t
            along = max(0., lanes[action] - weight)
            return retained, weight + min(weight, .45 * along), distance
        _, _, _, x, y, best, progress = max(targets, key=priority)
        self.target = (x, y)
        return best if progress[best] > progress[current] + .02 else current
