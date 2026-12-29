"""Reward calculation from exact bridge state instead of screen pixels."""

from collections import deque
from math import hypot
from typing import Any, Mapping, Optional

from brotato_ai.domain.actions import ACTION_VECTORS


def wall_terms(state, requested):
    """Price the proposed velocity against the two closest arena sides.

    PPO records the sampled input even when the arbiter intervenes. Measure
    the direction it actually asked for. Crossing into the edge costs more
    than the return trip can earn. Tangential movement is neutral.
    """
    player, arena = state.get("player") or {}, state.get("arena") or {}
    p = player.get("position") or {}
    if not p or state.get("phase") != "combat":
        return 0., 0.
    x, y = _number(p.get("x")), _number(p.get("y"))
    w, h = _number(arena.get("width")), _number(arena.get("height"))
    if min(w, h) <= 0.:
        return 0., 0.
    dx, dy = ACTION_VECTORS[requested]
    speed = max(150., _nested(state, "combat", "move_speed", 450.))
    reach = min(.25*min(w, h), .54*speed)
    def value(space, inward):
        proximity = max(0., 1.-max(0., space)/reach)
        return proximity * inward * (.34 if inward > 0 else .64)
    axes = ((x-24, dx) if x <= w*.5 else (w-24-x, -dx),
            (y-36, dy) if y <= h*.5 else (h-12-y, -dy))
    # Estimate the fraction of squared input lost to clipping over one
    # nominal 24 Hz decision. A diagonal against one wall loses at most
    # half its power. An idle request or a tangent loses none.
    stride = speed / 24.
    blocked = sum(max(0., -inward-max(0., space)/stride)**2
                  for space, inward in axes)
    return sum(value(*axis) for axis in axes), blocked


def proposal_reward(state, info, log_probability):
    """Dense, bounded cost of the policy's own avoidable danger."""
    # On Bull 205455 wave 5, 619/955 readings marked *all* directions
    # for projectile exposure. The same unavoidable exposure is not a
    # choice the actor can improve. Retain actual damage in U and C.
    alternatives = info.get("reward_alternatives", ())
    shots = info.get("hazard_projectile_risk", 0.) - min((a.projectile_total for a in alternatives), default=0.)
    warning = info.get("hazard_indicator_risk", 0.) - min((a.indicator for a in alternatives), default=0.)
    enemy = info.get("hazard_enemy_risk", 0.) - min((a.enemy_total for a in alternatives), default=0.)
    enemy = min(1., max(0., enemy))
    balance, blocked = wall_terms(state, info["requested_action"])
    # A return from a wall that enters an imminent attack earns no bonus.
    hazard = min(1., max(0., shots, warning))
    # The first point of excess risk already removes the exit bonus.
    # Wave 4 bullet hits within six ticks were more frequent at excess
    # >=3 than at [1,3). Keep that distinction with a bounded slope.
    severe_shot = min(1., max(0., (shots-1.)/2.))
    # Sustained outward input accumulated a -400 penalty in 2,253
    # decisions. Cap its cost per step so it cannot dwarf wave completion.
    # Boost useful, unlikely exits, without changing sampling or inputs.
    novelty = min(4., max(1., -float(log_probability)))
    effort = max(0., balance)*(1.-hazard)*(1.-.5*enemy)
    # Additional cost only for avoidable wall pressure. Compare all
    # three attack risks on the SAME alternative. Independent minima
    # can describe an impossible escape when the wall provides cover.
    boundary = info.get("hazard_boundary_risk", 0.)
    avoidable = 0.
    if balance < 0. and boundary > 0.:
        best = min((a.boundary_total for a in alternatives
                    if a.projectile_total <= info.get("hazard_projectile_risk", 0.)
                    and a.enemy_total <= info.get("hazard_enemy_risk", 0.)
                    and a.indicator <= info.get("hazard_indicator_risk", 0.)), default=boundary)
        avoidable = max(0., boundary-best) / max(1., boundary)
    # At most 0.08 more weighted points per step, including the approach.
    outward = min(1., max(0., -balance/.64))
    return (.08 - .16*blocked - .16*avoidable*outward + .09*min(0., balance) + novelty*effort
            - .28*hazard - .16*severe_shot - .04*enemy)


class BullTravelReward:
    """Credit actual progress over a rolling half second while recovering."""

    def __init__(self):
        self.positions = deque()
        self.last = None

    def step(self, before, after, info):
        wave = (before.get("wave") or {}).get("number")
        player = before.get("player") or {}
        p = player.get("position")
        q = (after.get("player") or {}).get("position")
        start, end = before.get("physics_frame"), after.get("physics_frame")
        hz = before.get("physics_hz") or 60
        if (before.get("phase") != "combat" or after.get("phase") != "combat"
                or wave != (after.get("wave") or {}).get("number")
                or not p or not q or start is None or end is None or not 0 < end-start <= 6):
            self.positions.clear()
            self.last = None
            return 0.
        if self.last != (wave, start):
            self.positions.clear()
        self.last = (wave, end)
        self.positions.append((start, p["x"], p["y"]))
        while len(self.positions) > 1 and self.positions[0][0] < end-hz*.5:
            self.positions.popleft()
        frame, x, y = self.positions[0]
        if (end-frame < hz*.4 or info["applied_action"] != info["requested_action"]
                or not info["applied_action"] or info.get("hazard_projectile_risk", 0.) >= .1
                or info.get("hazard_indicator_risk", 0.) >= .1):
            return 0.
        health = player["health"] / max(1., player["max_health"])
        need = min(1., max(0., (.85-health)/.35))
        distance = hypot(q["x"]-x, q["y"]-y)
        progress = distance - hypot(p["x"]-x, p["y"]-y)
        # In six Bull runs, half-second windows above 375 units/s on
        # wave 9 showed lower HP loss but also fewer pickups. Pay only
        # incremental distance so stopping cannot coast on earlier motion.
        speed = distance*hz/(end-frame)
        travel = min(1., speed/375.)*min(1., max(0., progress*hz/(375.*(end-start))))
        # In nine Bull runs, excess enemy risk >=3 was followed by a
        # body hit within six ticks more often than excess below 0.1.
        # Avoid paying for speed into a crowd while trying to recover.
        # Ignore any exposure common to all nine directions.
        enemy = info.get("hazard_enemy_risk", 0.)
        floor = min((r.enemy_total for r in info.get("reward_alternatives", ())), default=enemy)
        danger = min(1., max(0., (enemy-floor)/3.))
        return need*(.18*travel*(1.-danger) - .06*danger)


def voluntary_hold(before, after, action, proposed, previous_frames):
    """Count stationary physics frames only across consecutive voluntary stops."""
    if action != 0 or proposed != 0 or before.get("phase") != "combat" or after.get("phase") != "combat":
        return 0
    if ((before.get("wave") or {}).get("number") != (after.get("wave") or {}).get("number")
            or before.get("session") != after.get("session")):
        return 0
    p = (before.get("player") or {}).get("position")
    q = (after.get("player") or {}).get("position")
    if not p or not q or any(k not in p or p[k] != q.get(k) for k in ("x", "y")):
        return 0
    frames = _number(after.get("physics_frame")) - _number(before.get("physics_frame"))
    return previous_frames + frames if 0 < frames <= 6 else 0


def character_reward(before, after, action, *, proposed=None, log_probability=0., held_frames=0,
                     projectile_risk=0.):
    """Value outcomes of the actual move, independent of the scripted suggestion."""
    from brotato_ai.control.battle_tactics import approach_style
    combat = before.get("combat") or {}
    wave = before.get("wave") or {}
    if (not combat.get("character_id") or before.get("phase") != "combat"
            or after.get("phase") != "combat"
            or wave.get("number") != (after.get("wave") or {}).get("number")):
        return 0.
    style = approach_style(combat, wave)
    player = before.get("player") or {}
    position = player.get("position") or {}
    x, y = _number(position.get("x")), _number(position.get("y"))
    cap = max(1., _number(player.get("max_health")))
    hp = _nested(after, "player", "health") - _nested(before, "player", "health")
    kills = max(0., min(8., _nested(after, "counters", "kills") - _nested(before, "counters", "kills")))
    gain = max(0., min(25., _nested(after, "counters", "materials") - _nested(before, "counters", "materials")))
    def distance(p):
        return hypot(_number(p.get("x"))-x, _number(p.get("y"))-y)
    dx, dy = ACTION_VECTORS[action]
    def alignment(p, vx=dx, vy=dy):
        d = distance(p)
        if d < 25.:
            return 0.
        return ((_number(p.get("x"))-x)*vx + (_number(p.get("y"))-y)*vy)/d
    if style in ("bank", "turrets"):
        slings = [w for w in combat.get("weapons") or () if "slingshot" in w.get("id", "")]
        moving_shot = style == "bank" and bool(slings)
        targets = [e["position"] for e in before.get("enemies") or ()
                   if e.get("position") and not e.get("dead")]
        nearest = min(map(distance, targets), default=float("inf"))
        towers = [t for t in before.get("turrets") or () if isinstance(t, Mapping)]
        cover = min(3, sum(distance(t) < 435 for t in towers))
        toward = alignment(min(towers, key=distance)) if towers and not cover else 0.
        # Price only a voluntary, low-risk stop outside firing range.
        paths = before.get("projectile_paths") or {}
        # The trajectory estimate already includes the bridge path term.
        # Keep the path as a floor for incomplete observations.
        idle_risk = (max(projectile_risk, _number((paths.get("action_risk") or [0.])[0]))
                     + _number((paths.get("enemy_action_risk") or [0.])[0]))
        reach = max((_number(w.get("range"), 300.) for w in slings), default=0.)
        firing = moving_shot and nearest <= reach
        stationary = (style == "bank" and action == 0 and proposed == 0 and hp >= 0
                      and wave.get("number") != 20 and idle_risk < .1 and not before.get("attack_indicators")
                      and nearest >= 170 and not firing)
        cash = _nested(before, "counters", "materials")
        rate = min(25, max(1, int(cash)*3//100))
        bank = 0.
        if stationary:
            rarity = min(4., max(1., -float(log_probability)))
            timing = before.get("action_timing") or ()
            dest = (after.get("player") or {}).get("position")
            sustained = bool(timing and timing[0] == 0 and dest and distance(dest) == 0.)
            # At one material per second, 214252 earned two likely
            # payments but spent over a third of wave 4 stationary.
            # Cap shaping by income so short cheap stops cannot dominate.
            bank = .02*rarity
            if sustained:
                seconds = held_frames / max(1., _number(before.get("physics_hz"), 60.))
                bank += min(.10*rate, .50, .4*seconds)*rarity
                if seconds >= .9:
                    bank += .10*min(gain, rate)
        if moving_shot:
            # Movement nearly doubled nominal tier I output in 210056.
            # Measure displacement, so pushing into a wall earns no credit.
            dest = (after.get("player") or {}).get("position")
            moving = bool(dest and distance(dest) > 1.)
            travel = 0.
            if moving and proposed == action and action and hp >= 0:
                coins = [p["position"] for p in before.get("pickups") or ()
                         if p.get("category") == "material" and p.get("position")
                         and 25. <= distance(p["position"]) <= 350.]
                if coins:
                    travel = .12 * alignment(min(coins, key=distance))
                if firing:
                    # Value a sidestep that maintains fire more than
                    # closing straight into an oncoming body.
                    lateral = 1. - abs(alignment(min(targets, key=distance)))
                    travel += .035 + .12*lateral
            return bank + travel + .15*kills + .06*gain + 5*min(0., hp)/cap
        return .012*cover + .15*toward + .10*kills + bank + .02*gain + 4*min(0., hp)/cap
    if style in ("explode", "retaliate", "heal_hit", "fangs"):
        nearby = [e["position"] for e in before.get("enemies") or ()
                  if e.get("position") and not e.get("dead") and distance(e["position"]) < 260]
        count = sum(distance(p) < 150 for p in nearby)
        grouped = min(4, count) if hp < 0 and style == "explode" else 0
        pressure = 0.
        if style == "explode" and nearby:
            health = _number(player.get("health"))/cap
            # An outward input in a corner can point away from the crowd
            # without gaining any distance. Credit only the part of each
            # applied component supported by observed displacement. The
            # previous input can still account for some of that motion.
            dest = (after.get("player") or {}).get("position") or {}
            stride = max(150., _number(combat.get("move_speed"), 450.)) / 24.
            def realized(component, delta):
                if component * delta <= 0.:
                    return 0.
                return min(component, delta/stride) if component > 0 else max(component, delta/stride)
            vx = realized(dx, _number(dest.get("x"), x)-x)
            vy = realized(dy, _number(dest.get("y"), y)-y)
            # A packed approach is valuable while another blast is
            # affordable. As HP falls, creating distance earns recovery time.
            pressure = .32*(health-.50) * sum(alignment(p, vx, vy) for p in nearby) / len(nearby)
            # In seven Bull losses, 65 of the final 70 damage events
            # occurred within 150 units of two walls. Fade the contact
            # bonus as HP falls and charge for staying in a crowded corner.
            reserve = min(1., max(0., (.75-health)/.5))
            grouped *= 1.-reserve
            arena = before.get("arena") or {}
            width, height = _number(arena.get("width")), _number(arena.get("height"))
            if width > 300 and height > 300 and dest:
                px, py = _number(dest.get("x"), x), _number(dest.get("y"), y)
                clearance = max(min(px-24, width-24-px), min(py-36, height-12-py))
                depth = max(0., 1.-max(0., clearance)/150.)
                pressure -= .25*reserve*depth
        if style == "explode":
            # In 215927 wave 9, 44 kills and 44 materials accompanied
            # a net loss of 15/63 HP in five seconds. Even 44 kills
            # alone paid 8.8 points. Price that reserve loss at 10
            # points before weighting. A recovery repays the same amount.
            health = _number(player.get("health"))/cap
            def deficit(fraction):
                return max(0., .85-fraction)
            recovery = 42.*(deficit(health)-deficit(health+hp/cap))
            kill_value = .20*max(.15, min(1., health/.85))
            return kill_value*kills + .045*gain + .08*grouped + pressure + 3*hp/cap + recovery
        return .20*kills + .045*gain + .08*grouped + pressure + 3*hp/cap
    if style in ("evade", "preserve", "shield", "trees"):
        return .04*gain + 7*min(0., hp)/cap + .015*(action != 0)
    if style in ("harvest", "fruit", "forage", "food", "medical", "leech"):
        return .07*gain + .075*kills + 5*hp/cap
    return .18*kills + .025*gain + 4*min(0., hp)/cap + .02*(style == "burst" and action == 0)


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _nested(state: Mapping[str, Any], group: str, key: str, default: float = 0.0) -> float:
    value = state.get(group, {})
    return _number(value.get(key), default) if isinstance(value, Mapping) else float(default)


class ApiRewardEngine:
    """Outcome-dominant reward for combat and structured menu transitions.

    The previous reward made kills and materials too valuable relative to
    surviving a wave.  This version keeps those signals as small shaping terms
    while making wave completion, death, and victory the dominant objectives.
    ``last_components`` is exposed for TensorBoard diagnostics and does not
    change the public ``step() -> float`` API.
    """

    SURVIVAL_REWARD = 0.02
    POSITIVE_HEALTH_SCALE = 2.0
    NEGATIVE_HEALTH_SCALE = 8.0
    MATERIAL_REWARD = 0.045  # Three times the original 0.015 pickup reward.
    KILL_REWARD = 0.10
    WAVE_ADVANCE_BASE = 25.0
    WAVE_ADVANCE_SCALE = 2.0
    WAVE_CLEAR_REWARD = 40.0
    # Keep terminal outcomes dominant without producing the 4,000+ value loss
    # observed in the wave-20 curriculum. The old -270 spike made the critic
    # effectively constant and stopped useful policy updates.
    DEATH_PENALTY_BASE = 40.0
    DEATH_PENALTY_SCALE = 1.5
    VICTORY_REWARD = 180.0

    def __init__(self, *, late_wave_focus: bool = False):
        self.previous: Optional[Mapping[str, Any]] = None
        self.last_components: dict[str, float] = {}
        self.late_wave_focus = bool(late_wave_focus)

    def reset(self, state: Mapping[str, Any]) -> None:
        self.previous = state
        self.last_components = {}

    def step(self, state: Mapping[str, Any], *, dense_scale: float = 1.0) -> float:
        """Compute reward; only dense survival shaping is time-normalized."""
        dense_scale = max(0.0, float(dense_scale))
        wave_number = max(0.0, _nested(state, "wave", "number"))
        # Survival is deliberately small but present at every combat sample;
        # terminal outcomes and wave completion remain much larger.
        late_wave_scale = 1.0 + min(20.0, wave_number) * 0.05
        focused = self.late_wave_focus and wave_number >= 18.0
        if focused:
            late_wave_scale *= 2.0
        components = {
            "survival": self.SURVIVAL_REWARD * late_wave_scale * dense_scale
            if state.get("phase") == "combat"
            else 0.0,
            "health": 0.0,
            "kills": 0.0,
            "materials": 0.0,
            "wave_advance": 0.0,
            "wave_clear": 0.0,
            "death": 0.0,
            "victory": 0.0,
        }
        previous = self.previous
        if previous is not None:
            old_max = max(1.0, _nested(previous, "player", "max_health", 1.0))
            new_max = max(1.0, _nested(state, "player", "max_health", old_max))
            old_hp = _nested(previous, "player", "health") / old_max
            new_hp = _nested(state, "player", "health") / new_max
            hp_delta = new_hp - old_hp
            components["health"] += hp_delta * (
                self.POSITIVE_HEALTH_SCALE
                if hp_delta > 0
                else self.NEGATIVE_HEALTH_SCALE
            )

            materials_delta = _nested(state, "counters", "materials") - _nested(
                previous, "counters", "materials"
            )
            components["materials"] += max(0.0, min(5.0, materials_delta)) * self.MATERIAL_REWARD
            kills_delta = _nested(state, "counters", "kills") - _nested(
                previous, "counters", "kills"
            )
            components["kills"] += max(0.0, min(4.0, kills_delta)) * self.KILL_REWARD
            wave_delta = _nested(state, "wave", "number") - _nested(previous, "wave", "number")
            components["wave_advance"] += max(0.0, wave_delta) * (
                self.WAVE_ADVANCE_BASE
                + min(20.0, wave_number) * self.WAVE_ADVANCE_SCALE
            )
            if (
                previous.get("phase") == "combat"
                and state.get("phase") == "wave_end"
                and not state.get("dead")
            ):
                components["wave_clear"] += self.WAVE_CLEAR_REWARD * (2.0 if focused else 1.0)
        if state.get("dead"):
            components["death"] -= (
                self.DEATH_PENALTY_BASE + min(20.0, wave_number) * self.DEATH_PENALTY_SCALE
            ) * (1.25 if focused else 1.0)
        if state.get("victory"):
            components["victory"] += self.VICTORY_REWARD
        self.previous = state
        self.last_components = components
        return float(sum(components.values()))
