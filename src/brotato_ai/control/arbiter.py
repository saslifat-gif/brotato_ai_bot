"""One action-resolution pipeline and one final bridge writer."""

from __future__ import annotations

from collections import deque
from math import hypot
from typing import Any, Mapping, Protocol

from brotato_ai.control.hazards import (
    UnifiedHazardScorer, _enemy_is_boss, _items, _mapping, _number, _xy,
)
from brotato_ai.control.native_separation import native_decision_scope
from brotato_ai.control.recovery import CrowdRecoveryGuard
from brotato_ai.control.enemy_profiles import EnemyForecast
from brotato_ai.control.materials import MaterialTargetTracker
from brotato_ai.domain.actions import MoveAction, ACTION_VECTORS
from brotato_ai.domain.decisions import DecisionTrace, SafetyDecision
from brotato_ai.domain.state import StateSnapshot


def _wall_escape(threats, risks, action, px, py, width, height, speed, radius):
    """Check for a safe slide along one wall when an elite cuts off the exit."""
    moving = [
        (*_xy(e["position"]), *_xy(e.get("velocity")))
        for e in threats if e.get("position")
    ]
    horizon = .45

    def point(key, t):
        dx, dy = ACTION_VECTORS[key]
        x = min(width - radius, max(radius, px + dx * speed * t))
        y = min(height - radius, max(radius, py + dy * speed * t))
        return x, y

    def clearance(key):
        # A diagonal input retains motion along the unblocked axis. Split
        # at each wall contact, then minimize relative distance on each leg.
        dx, dy = ACTION_VECTORS[key]
        times = [0.0, horizon]
        for pos, size, velocity in ((px, width, dx * speed), (py, height, dy * speed)):
            if velocity:
                wall = size - radius if velocity > 0 else radius
                contact = (wall - pos) / velocity
                if 0 < contact < horizon:
                    times.append(contact)
        times.sort()
        nearest = float("inf")
        for start, end in zip(times[:-1], times[1:], strict=True):
            x, y = point(key, start)
            tx, ty = point(key, end)
            for ex, ey, vx, vy in moving:
                rx, ry = x - ex - vx * start, y - ey - vy * start
                ux, uy = tx - x - vx * (end - start), ty - y - vy * (end - start)
                t = max(0., min(1., -(rx * ux + ry * uy) / max(1e-9, ux * ux + uy * uy)))
                nearest = min(nearest, hypot(rx + t * ux, ry + t * uy))
        return nearest

    base = clearance(action)
    if base >= 200.0:
        return action
    current = risks[action]
    best, best_gap = action, base
    for key, risk in risks.items():
        if not key or key == action:
            continue
        if risk.indicator > current.indicator or risk.projectile_total > current.projectile_total:
            continue
        if risk.enemy_total > current.enemy_total or risk.boundary_path > current.boundary_path:
            continue
        # Only relax the projected wall penalty. Keep enough forward motion
        # for a real exit and never steer back into a two-wall trap.
        x, y = point(key, horizon)
        if hypot(x - px, y - py) < .65 * speed * horizon:
            continue
        if max(min(x, width - x), min(y, height - y)) < 240.0:
            continue
        gap = clearance(key)
        if gap > base + 35.0 and gap > best_gap:
            best, best_gap = key, gap
    return int(best)


def _elite_escape(payload, threats, risks, action, previous_action):
    """Turn early near an elite or a wall, keeping just enough room to dodge."""
    current = risks[action]
    player = _mapping(payload.get("player"))
    if not player.get("position"):
        return action
    px, py = _xy(player["position"])
    arena = _mapping(payload.get("arena"))
    width = _number(arena.get("width"), 1920.0)
    height = _number(arena.get("height"), 1080.0)
    speed = max(150.0, _number(_mapping(payload.get("combat")).get("move_speed"), 300.0))
    bodies = [_xy(enemy["position"]) for enemy in threats if enemy.get("position")]

    if bodies and min(px, py, width - px, height - py) < 240.0:
        slide = _wall_escape(threats, risks, action, px, py, width, height, speed,
                             max(24.0, _number(player.get("radius"), 28.0)))
        if slide != action:
            return slide

    def pressure(key):
        dx, dy = ACTION_VECTORS[key]
        # Boss crossing and bullet paths are already in the unified score.
        # Reserve room for the next turn, before reaching the hard wall margin.
        x, y = px + dx * speed * .70, py + dy * speed * .70
        x_wall = max(0.0, 1.0 - min(x, width - x) / 260.0)
        y_wall = max(0.0, 1.0 - min(y, height - y) / 260.0)
        corner = 2.0 * (x_wall**2 + y_wall**2) + 3.0 * x_wall * y_wall
        # Sampling just the end can reward running straight through an elite.
        near = 0.0
        for ex, ey in bodies:
            along = (ex - px) * dx + (ey - py) * dy
            travel = max(.24 * speed, min(along, .70 * speed))
            distance = hypot(px + dx * travel - ex, py + dy * travel - ey)
            near += max(0.0, 1.0 - distance / 400.0)**2
        return corner + 5.0 * near

    warned = any(w.get("slash_frames") or w.get("shape") == "circle"
                 for w in _items(payload.get("attack_indicators")))
    room = pressure(action) if bodies else 0.0
    if room < .10 and not (warned and current.indicator > 0):
        return action
    best, best_cost = action, current.total + room
    # Keep the current move on near ties. A safer turn must not buy space
    # by entering a projectile, a warning or an immediate body collision.
    for key, risk in risks.items():
        # Never stop simply to avoid a future corner. Waiting can still
        # be useful when it is the only way to miss an incoming strike.
        if key == MoveAction.IDLE and not (warned and risk.indicator < current.indicator):
            continue
        if key == action or risk.indicator > current.indicator + 1e-6:
            continue
        if risk.projectile_total > current.projectile_total + 1e-6:
            continue
        if risk.total > current.total + .07:
            continue
        if risk.enemy + risk.enemy_path > current.enemy + current.enemy_path + .10:
            continue
        if risk.boundary_total > current.boundary_total + .15:
            continue
        switch = .15 if key != previous_action else .08
        cost = risk.total + (pressure(key) if bodies else 0.0) + switch
        if cost < best_cost:
            best, best_cost = key, cost
    return int(best)


class FinalActionTransport(Protocol):
    def _write_final_action(
        self, action: int, sequence: int, timeout_sec: float = 10.0, *, stop_exit: int = 0
    ) -> None: ...


class FinalActionArbiter:
    """Resolve policy -> unified hazard -> explicit recovery -> final action."""

    def __init__(
        self,
        *,
        safety_shield: UnifiedHazardScorer,
        crowd_recovery_guard: CrowdRecoveryGuard,
        trajectory_guard: bool = False,
    ):
        if crowd_recovery_guard.shield is not safety_shield:
            raise ValueError("crowd recovery must reuse the unified hazard scorer")
        self.enemy_forecast = EnemyForecast()
        self.material_tracker = MaterialTargetTracker()
        self._idle_context = None
        self._idle_ms = 0.0
        self.safety_shield = safety_shield
        self.trajectory_guard = trajectory_guard
        self._orbit = None
        self.policy_fraction = 0.
        self._budget_context = None
        self._recent_overrides = deque()
        self._move_count = 0
        self.crowd_recovery_guard = crowd_recovery_guard

    def reset(self) -> None:
        self.enemy_forecast = EnemyForecast()
        self._orbit = None
        self._budget_context = None
        self._recent_overrides.clear()
        self._move_count = 0
        self.crowd_recovery_guard.reset()
        self.material_tracker.reset()
        self._idle_context = None
        self._idle_ms = 0.0

    def _resolve_idle(self, snapshot, risks, action, interval_ms):
        """Recheck the final choice after safe-zone and material adjustments."""
        context = (snapshot.session, snapshot.wave_number)
        idle = risks[0]
        danger = idle.enemy + idle.enemy_path + idle.indicator + idle.projectile_total
        if (action != MoveAction.IDLE or snapshot.phase != "combat"
                or not self.safety_shield.enabled or danger < 0.22):
            self._idle_context = None
            self._idle_ms = 0.0
            return action, 0.0

        # Only count time since a previous dangerous idle in the same wave.
        if self._idle_context == context:
            self._idle_ms += interval_ms if interval_ms > 0 else 1000.0 / 24
        else:
            self._idle_ms = 0.0
            self._idle_context = context
        elapsed = self._idle_ms
        if elapsed < 200:
            return action, elapsed

        # Keep waiting if every direction would introduce a new threat.
        candidates = [
            key for key, r in risks.items()
            if key != MoveAction.IDLE and r.total <= idle.total
            and r.projectile_total <= idle.projectile_total
            and r.indicator <= idle.indicator
            and r.boundary_total <= idle.boundary_total
            and r.enemy + r.enemy_path <= idle.enemy + idle.enemy_path
            and r.enemy + r.enemy_path + r.indicator + r.projectile_total < danger
        ]
        if not candidates:
            return action, elapsed
        self._idle_context = None
        self._idle_ms = 0.0
        return min(candidates, key=lambda key: risks[key].total), elapsed

    def _spend_override(self, snapshot, requested, guard, risks, blocked, urgent):
        """Share one hard movement budget across all six intervention stages."""
        context = (snapshot.session, snapshot.wave_number)
        if self._budget_context != context:
            self._budget_context = context
            self._wave_count = self._wave_spent = 0
        self._wave_count += 1
        self._move_count += 1
        recent = self._recent_overrides
        while recent and self._move_count - recent[0] >= 100:
            recent.popleft()
        if (guard == requested or len(recent) >= 9 or
                100*(self._wave_spent+1) > 9*self._wave_count):
            return False
        a, b = risks[requested], risks[guard]
        urgent |= (requested in blocked or a.indicator > b.indicator
                   or a.projectile_total > b.projectile_total + .10
                   or a.total > b.total + .65)
        if not urgent:
            return False
        self._wave_spent += 1
        recent.append(self._move_count)
        return True

    @native_decision_scope
    def apply(
        self,
        state: Mapping[str, Any] | StateSnapshot,
        requested_action: int,
        *,
        previous_action: int | None = None,
        state_interval_ms: float = 0.0,
        control_interval_ms: float = 0.0,
    ) -> DecisionTrace:
        snapshot = StateSnapshot.from_payload(state)
        requested = int(MoveAction(int(requested_action)))
        risks = self.safety_shield.all_risks(snapshot)
        if self.safety_shield.enabled:
            risks = self.enemy_forecast.apply(snapshot, risks)
        requested_risk = risks[requested]
        hazard_decision = self.safety_shield.choose(
            risks, requested, previous_action=previous_action
        )
        hazard_risk = risks[hazard_decision.applied_action]
        recovery_decision = self.crowd_recovery_guard.apply(
            snapshot,
            hazard_decision.applied_action,
            risks=risks,
            previous_action=previous_action,
            control_interval_ms=max(0.0, float(control_interval_ms)),
        )
        final_action = recovery_decision.applied_action
        payload = snapshot.payload
        threats = [e for e in _items(payload.get("enemies")) if _enemy_is_boss(e)]
        has_slash = any(w.get("slash_frames") for w in _items(payload.get("attack_indicators")))
        protect = bool(threats) or has_slash or (
            snapshot.wave_number >= 20 and bool(
                payload.get("attack_indicators") or payload.get("projectiles")
            )
        )
        blocked = self.enemy_forecast.blocked if self.safety_shield.enabled else ()
        if self.enemy_forecast.active and not protect:
            # A charge across one side of the map need not close every lane.
            # Keep the old veto for a tight escape or a move without a
            # second-turn trajectory check.
            player = payload.get("player") or {}
            cap = player.get("max_health") or 0
            protect = (not self.trajectory_guard or snapshot.wave_number >= 20
                       or payload.get("attack_indicators") or not cap
                       or (player.get("health") or 0) < .72 * cap
                       or sum(a != 0 and a not in blocked and r.indicator <= 0
                              and r.projectile_total < .02 and r.total-r.ranged_spacing <= .20
                              for a, r in risks.items()) < 2)
            protect = bool(protect)
        if protect:
            # Never let a saved material target redirect a boss escape.
            self.material_tracker.reset()
        else:
            final_action = self.material_tracker.apply(
                payload, risks, final_action,
                recovery=self.crowd_recovery_guard.active, blocked=blocked,
            )
        if self.crowd_recovery_guard.active and self.crowd_recovery_guard.safe_zone.target is not None:
            target = self.crowd_recovery_guard.safe_zone.target
            position = snapshot.payload.get("player", {}).get("position", {})
            dx, dy = target[0] - position.get("x", 0), target[1] - position.get("y", 0)
            chosen = ACTION_VECTORS[final_action]
            escape = ACTION_VECTORS[recovery_decision.applied_action]
            progress = dx * chosen[0] + dy * chosen[1]
            escape_progress = dx * escape[0] + dy * escape[1]
            # Collect on the way to safety instead of cancelling every coin choice.
            if progress <= 0 or progress < .70 * max(0., escape_progress):
                final_action = recovery_decision.applied_action
        material_override = final_action != recovery_decision.applied_action
        before_idle = final_action
        final_action, idle_ms = self._resolve_idle(
            snapshot, risks, final_action, control_interval_ms
        )
        idle_override = final_action != before_idle
        before_escape = final_action
        if snapshot.phase == "combat" and self.safety_shield.enabled and (threats or has_slash):
            final_action = _elite_escape(payload, threats, risks, final_action, previous_action)
        elite_override = final_action != before_escape
        before_guard = final_action
        tactic = ""
        input_delay_s = None
        stop_exit = 0
        if self.trajectory_guard and snapshot.phase == "combat" and self.safety_shield.enabled:
            from brotato_ai.control.trajectory import Orbit, avoid_contact
            if self._orbit is None:
                self._orbit = Orbit()
            pickup = (None if protect or self.crowd_recovery_guard.active or idle_override
                      else self.material_tracker.target)
            final_action = avoid_contact(payload, risks, final_action, previous_action, self._orbit,
                                         collecting=material_override and not idle_override,
                                         interval_ms=state_interval_ms, blocked=blocked, pickup=pickup)
            tactic = self._orbit.tactic
            input_delay_s = self._orbit.input_delay_s
            if final_action == 0:
                stop_exit = self._orbit.stop_exit
        trajectory_override = final_action != before_guard
        guard_action, guard_tactic = final_action, tactic
        limited = self.policy_fraction > 0 and snapshot.phase == "combat"
        eligible = limited and requested != guard_action
        spent = limited and self._spend_override(
            snapshot, requested, final_action, risks, blocked,
            bool(idle_override or self.crowd_recovery_guard.anti_stall_active and not requested))
        released = eligible and not spent
        if limited and not spent:
            stop_exit = 0
        if released:
            final_action = requested
            tactic, stop_exit = "", 0
        if elite_override or trajectory_override:
            self._idle_context = None
            self._idle_ms = 0.0
        applied_risk = risks[final_action]
        decision = SafetyDecision(
            requested,
            final_action,
            requested_risk.total,
            applied_risk.total,
        )
        enemy_contact_overridden = bool(
            decision.overridden
            and requested_risk.enemy_total - applied_risk.enemy_total >= 0.08
        )
        recovery_active = self.crowd_recovery_guard.active
        source = (
            "trajectory_escape"
            if trajectory_override
            else "elite_escape"
            if elite_override
            else "idle_escape"
            if idle_override
            else "material_pickup"
            if material_override
            else "crowd_recovery"
            if recovery_active
            else "hazard"
            if hazard_decision.overridden
            else "policy"
        )
        return DecisionTrace(
            decision=decision,
            hazard_decision=hazard_decision,
            recovery_decision=recovery_decision,
            requested_risk=requested_risk,
            hazard_risk=hazard_risk,
            applied_risk=applied_risk,
            source="policy" if released else source,
            guard_action=guard_action,
            guard_source=source,
            guard_tactic=guard_tactic,
            policy_fraction=self.policy_fraction,
            policy_eligible=bool(eligible),
            policy_released=released,
            recovery_active=recovery_active,
            safe_zone_target=self.crowd_recovery_guard.safe_zone.target,
            clearable_enemy_count=self.material_tracker.forecast.clearable_count,
            enemy_contact_overridden=enemy_contact_overridden,
            session=snapshot.session,
            tick=snapshot.tick,
            timestamp_ms=snapshot.timestamp_ms,
            state_interval_ms=max(0.0, float(state_interval_ms)),
            control_interval_ms=max(0.0, float(control_interval_ms)),
            all_risks=dict(risks),
            anti_stall_active=idle_override or self.crowd_recovery_guard.anti_stall_active,
            dangerous_idle_ms=idle_ms,
            wave_number=snapshot.wave_number,
            pickup_suppressed=protect,
            boss_context={
                "player": _xy(payload["player"].get("position")),
                "slash_count": sum(bool(w.get("slash_frames")) for w in _items(payload.get("attack_indicators"))),
                "before_escape": int(before_escape),
                "threats": [
                    {"id": e.get("id"), "elite": bool(e.get("is_elite")),
                     "position": _xy(e.get("position")), "velocity": _xy(e.get("velocity"))}
                    for e in threats
                ],
            } if threats and payload.get("player") else None,
            idle_escape_ms=self.crowd_recovery_guard.idle_escape_ms,
            tactical_state=self.crowd_recovery_guard.state_name,
            battle_tactic=tactic,
            input_delay_s=input_delay_s,
            stop_exit=stop_exit,
            escape_remaining=int(self.crowd_recovery_guard.remaining),
            escape_side=int(self.crowd_recovery_guard.escape_side),
            escape_remaining_ms=float(getattr(self.crowd_recovery_guard, "remaining_ms", 0.0)),
        )


CombatDecisionPipeline = FinalActionArbiter


class FinalActionWriter:
    """The sole production owner allowed to emit a movement action."""

    def __init__(self, transport: FinalActionTransport, *, timeout_sec: float = 10.0):
        self.transport = transport
        self.timeout_sec = max(0.1, float(timeout_sec))
        self.write_count = 0

    def write(self, trace: DecisionTrace, sequence: int) -> None:
        timed = {"stop_exit": trace.stop_exit} if trace.stop_exit else {}
        self.transport._write_final_action(
            trace.decision.applied_action,
            int(sequence),
            timeout_sec=self.timeout_sec,
            **timed,
        )
        self.write_count += 1
