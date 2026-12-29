"""Short-horizon contact avoidance for the Danger 5 runner.

Each possible first input gets a second turn. Compute swept distances on
every segment, allowing ordinary pursuers to turn too. Committed dashes
stop at the walls while bullets keep travelling. Only the first input is
used, then we solve again with the next live observation.
"""
from __future__ import annotations

from math import ceil, hypot

import numpy as np

from brotato_ai.control.enemy_profiles import committed_dash, vec
from brotato_ai.control.input_delay import MovementClock
from brotato_ai.control.risk import RISK_APPETITE
from brotato_ai.control.attack_movement import edge_material, sidestep, timed_volley, volley_target, warning_shot
from brotato_ai.control.trades import SPECIAL, closing_burst, hit_price, material_run, paid_contact
from brotato_ai.control.battle_tactics import approach_style, attack_reach, direct_rate, ready_by, tactical_move
from brotato_ai.domain.actions import ACTION_VECTORS


DIRECTIONS = np.array(list(ACTION_VECTORS.values()), dtype=float)
FIRST = np.repeat(DIRECTIONS, 9, axis=0)
SECOND = np.tile(DIRECTIONS, (9, 1))
TURN = 1. - (FIRST * SECOND).sum(axis=1)
CONTAINERS = frozenset(("playerprojectiles", "enemyprojectiles", "projectiles"))
ROUTE_STEPS = ((.08, 1.), (.09, .85), (.10, .56), (.12, .37), (.15, .21))
# One 24 Hz input plus an extra 60 Hz physics frame for a firing pause.
PULSE_STEPS = ((.06, 1.), (.11, .85), *ROUTE_STEPS[2:])
ROUTE_HORIZON = sum(step for step, _ in ROUTE_STEPS)


class BulletMotion:
    """Recover unreported bullet motion and the pause after a charge.

    Use two control intervals to reduce physics-tick jitter. Do not reuse a
    track after a gap, a wave transition or a long interval between frames.
    """
    def __init__(self):
        self.context = None
        self.last = {}
        self.prior = {}
        self.dashes = {}

    def measure(self, state):
        now = state.get("published_at_ms")
        key = state.get("session"), state.get("wave", {}).get("number")
        if key != self.context or now is None:
            self.context, self.last, self.prior = key, {}, {}
            self.dashes = {}
        if now is None:
            return {}
        current, result = {}, {}
        for obj in state.get("projectiles", ()):
            uid = obj.get("runtime_id")
            if (not uid or obj.get("dead") or not obj.get("hostile", True)
                    or not obj.get("position") or hypot(*vec(obj.get("velocity"))) >= 1.):
                continue
            x, y = vec(obj["position"])
            current[uid] = (now, x, y)
            previous = self.last.get(uid)
            if not previous or not 8 <= now - previous[0] <= 110:
                continue
            at, a, b = self.prior.get(uid, previous)
            if not 8 <= now - at <= 170:
                at, a, b = previous
            dt = (now-at) * .001
            vx, vy = (x-a) / dt, (y-b) / dt
            if 10 < hypot(vx, vy) <= 2200:
                result[uid] = (vx, vy)
        self.prior, self.last = self.last, current
        # Soldier w18. A horned charger can briefly report zero just
        # after a dash, then turn to chase at 587 px/s. Do not infer a
        # chase from standing still before the dash or from a stale ID.
        dashes = {}
        for e in state.get("enemies", ()):
            if e.get("id") != "horned_charger" or not e.get("runtime_id") or e.get("dead"):
                continue
            uid = e["runtime_id"]
            v = hypot(*vec(e.get("velocity")))
            if v >= 800 and e.get("is_charging"):
                dashes[uid] = (now, v)
            elif (v < 15 and uid in self.dashes and not e.get("is_attacking")
                  and 8 <= now-self.dashes[uid][0] <= 110):
                # 1,087 -> 587 in the recorded turn. Bound the estimate
                # to observed walking speeds for this species.
                result[("resume", uid)] = min(638., max(425., .54 * self.dashes[uid][1]))
        self.dashes = dashes
        return result


def objects(state, px, py, radius, speed, measured=None):
    """Return reachable actors only. Bridge containers have no collision shape."""
    for bullet, collection in ((False, "enemies"), (True, "projectiles")):
        for obj in state.get(collection, ()):
            if obj.get("dead") or not obj.get("position"):
                continue
            if bullet and (not obj.get("hostile", True) or obj.get("id") in CONTAINERS):
                continue
            x, y = vec(obj["position"])
            vx, vy = vec(obj.get("velocity"))
            if bullet and measured:
                vx, vy = measured.get(obj.get("runtime_id"), (vx, vy))
            distance, v = hypot(x-px, y-py), hypot(vx, vy)
            horned = not bullet and obj.get("id") == "horned_charger"
            resume = horned and measured and measured.get(("resume", obj.get("runtime_id")))
            if resume:
                # No motion during the estimated input delay, then turn.
                v = resume
            boss = any(obj.get(k) for k in ("is_boss", "is_elite", "boss_roster"))
            reach = radius + max(8., float(obj.get("radius") or (16 if bullet else 25)))
            if distance > reach + .57*(speed + v) + (180 if boss else 85):
                continue
            follows = (horned or "follow_target" in obj.get("movement_type", "") or
                       obj.get("id") in ("charger", "bruiser", "chaser", "baby_alien",
                                         "helmet_alien", "pursuer", "fin_alien"))
            # Boosted pursuers and fins can exceed the usual dash threshold
            # while still steering. A charging enemy commits to its line.
            tracking_limit = 780 if obj.get("id") in ("pursuer", "fin_alien") else 575
            if horned:
                tracking_limit = 650
            # The bridge's is_charging tag also names the enemy's *type*.
            # At walking speed a charger can still turn before attacking.
            committed = obj.get("is_charging") and obj.get("is_attacking")
            tracking = (not bullet and not boss and follows and not committed
                        and 15 < v < tracking_limit
                        and (bool(resume) or (px-x)*vx + (py-y)*vy > .45*distance*v))
            fragile = (not bullet and not boss and obj.get("id") == "baby_alien"
                       and 0 < (obj.get("health") or 0) <= 40)
            yield x-px, y-py, vx, vy, reach, v, tracking, boss, bullet, fragile


def input_lead(state, previous=None, interval_ms=0.):
    """Estimate travel under the prior input before the new one takes effect.

    The reported velocity can lag the first changed position by a step.
    Use the acknowledged direction and its delay forecast when available.
    """
    if previous is not None:
        speed = max(150., float(state.get("combat", {}).get("move_speed") or 300))
        vx, vy = speed * DIRECTIONS[int(previous)]
        if state.get("_input_delay_s") is not None:
            lag = state["_input_delay_s"]
            if not previous and state.get("stop_exit") and lag > 0:
                # Only the remainder of this pause can precede the next
                # command. Preserve the displacement when it ends mid-lag.
                steps = state["physics_frame"] - state["action_timing"][1]
                left = max(0., state["stop_steps"] - steps)/state["physics_hz"]
                vx, vy = max(0., 1.-left/lag)*speed*DIRECTIONS[state["stop_exit"]]
            return lag, vx, vy
        # A missed observation often means the last turn is still in
        # flight. Account for that extra travel, but ignore long gaps
        # between waves or during a reconnect.
        lag = .026
        if 51 < interval_ms <= 115:
            lag = min(.046, lag + .0006 * (interval_ms - 51))
        return lag, vx, vy
    return .016, *vec(state["player"].get("velocity"))


def wall_times(position, velocity, extent, inset, bounded, lag):
    """Time until each coasting enemy stops along one axis."""
    room = np.where(velocity < 0, position, extent-position) - inset
    speed = np.abs(velocity)
    stops = bounded & (speed > 0) & (room < speed * (ROUTE_HORIZON + lag))
    if not stops.any():
        return None
    # Keep an actor already beyond the estimated inset where it was seen.
    return np.divide(np.maximum(0., room), speed, where=stops,
                     out=np.full(speed.shape, np.inf))


def route_matrix(state, measured=None, previous=None, *, interval_ms=0., pulse=False, clearance=None):
    """Evaluate nine initial inputs, each with nine possible follow-up inputs."""
    player = state["player"]
    px, py = vec(player.get("position"))
    width = float(state.get("arena", {}).get("width", 1920))
    height = float(state.get("arena", {}).get("height", 1080))
    speed = max(150., float(state.get("combat", {}).get("move_speed") or 300))
    radius = max(16., float(player.get("radius") or 21))
    actors = list(objects(state, px, py, radius, speed, measured))
    if not actors:
        return None
    x, y, vx, vy, reach, v, tracking, boss, bullet, fragile = np.asarray(actors).T
    # Six SMGs can clear the closest weak target while moving. In a dense
    # pack give this one target less weight beyond the immediate input,
    # so a lone baby in front does not send us back into a pursuing swarm.
    focus = None
    if (fragile.any() and len(state.get("enemies", ())) >= 40
            and state.get("combat", {}).get("ranged_count", 0) == 6):
        nearest = int(np.where(bullet, np.inf, x*x + y*y).argmin())
        if fragile[nearest] and x[nearest]**2+y[nearest]**2 < 225**2:
            focus = nearest
    # An open corridor for an SMG is wider than the hitbox. Keep a larger
    # buffer beside a boss or a fast enemy that can cut across our next turn.
    # Dense hordes can stretch the control interval to 65–85 ms. Allow
    # roughly one extra physics tick of clearance on passing bullets.
    bullet_margin = 5 if len(state.get("enemies", ())) >= 35 else -5
    buffer = 19 + 9 * tracking + 27 * boss + bullet_margin * bullet
    margin = 80 + 60 * boss - 47 * bullet
    follow = tracking.astype(bool)
    can_turn = follow.any()
    weights = 1 + .65 * boss + .23 * bullet
    total = np.zeros(len(FIRST))
    ax = np.zeros(len(FIRST))
    ay = np.zeros(len(FIRST))
    # The reported damage circle is offset from the body's wall collider.
    # In the 2048 x 1536 arena the measured stops were x=24/2024 and
    # y=36/1524. Predict the same stop even during the input delay.
    lag, ux, uy = input_lead(state, previous, interval_ms)
    side, top, bottom = (24., 36., 12.) if radius == 21 else (radius, radius, radius)
    wall_x = min(width-side, max(side, px + lag*ux))
    wall_y = min(height-bottom, max(top, py + lag*uy))
    # A bruiser dashing down the arena stopped at the bottom edge and
    # hit us as we turned right. Preserve its sideways motion at the edge.
    # Bullets fly through. Pursuers adjust direction on every step below.
    bounded = ~follow & (bullet == 0)
    inset = np.minimum(20., reach - radius)
    stop_x = wall_times(px+x, vx, width, inset, bounded, lag)
    stop_y = wall_times(py+y, vy, height, inset, bounded, lag)
    x = x + (lag if stop_x is None else np.minimum(lag, stop_x))*vx - (wall_x-px)
    y = y + (lag if stop_y is None else np.minimum(lag, stop_y))*vy - (wall_y-py)
    elapsed = lag
    for i, (dt, discount) in enumerate(PULSE_STEPS if pulse else ROUTE_STEPS):
        # The input delay already advanced the player and the pursuers.
        # A walking charger can aim at that new position before our first
        # 80 ms step. Bullets and committed dashes keep their velocity.
        if can_turn:
            scale = v / np.maximum(1., np.sqrt(x*x+y*y))
            vx = np.where(follow, -x*scale, vx)
            vy = np.where(follow, -y*scale, vy)
        direction = FIRST if i == 0 or i == 1 and not pulse else SECOND
        tx = np.clip(ax + speed*dt*direction[:, 0], side-wall_x, width-side-wall_x)
        ty = np.clip(ay + speed*dt*direction[:, 1], top-wall_y, height-bottom-wall_y)
        if i == 1 and len(state.get("enemies") or ()) >= 14:
            # The next turn can look safe after starting straight towards
            # the wall. Near x=43 two pursuers trapped Demon before that
            # turn. Keep escape room on the first input, even on a side
            # halfway between corners. An actual impact still costs more.
            room_x = np.minimum(wall_x + tx - side, width - side - wall_x - tx)
            room_y = np.minimum(wall_y + ty - top, height - bottom - wall_y - ty)
            room = np.minimum(room_x, room_y)
            total += 1.38 * np.maximum(0., 1. - room/min(210., .35*speed + 38.))**2
        xt = dt if stop_x is None else np.clip(stop_x - elapsed, 0., dt)
        yt = dt if stop_y is None else np.clip(stop_y - elapsed, 0., dt)
        dx, dy = xt*vx - (tx-ax)[:, None], yt*vy - (ty-ay)[:, None]
        elapsed += dt
        fraction = np.clip(-(x*dx+y*dy) / np.maximum(1e-6, dx*dx+dy*dy), 0., 1.)
        mx, my = x + dx*fraction, y + dy*fraction
        gap = np.sqrt(mx*mx + my*my) - reach
        if clearance is not None:
            # Smallest physical separation over every swept segment,
            # before discounting, rewarding exits or predicting kills.
            np.minimum(clearance, gap.min(axis=1), out=clearance)
        x, y = x+dx, y+dy
        end_gap = np.sqrt(x*x+y*y) - reach
        # If already overlapping, credit the fastest exit. Never give this
        # credit for deliberately passing through a new actor.
        gap = np.where(fraction < .001, .4*gap + .6*end_gap, gap)
        danger = np.maximum(0., 1. - gap/buffer)
        buffer_cost = np.maximum(0., 1. - np.maximum(0., end_gap)/margin)
        costs = weights * (17. * danger**2 + 1.65 * buffer_cost**2)
        if focus is not None and i > 0:
            costs[:, focus] *= .18
        total += discount * (.74*costs.max(axis=1) + .26*costs.sum(axis=1))
        ax, ay = tx, ty
    wall_dx = np.minimum(wall_x+ax, width-wall_x-ax)
    wall_dy = np.minimum(wall_y+ay, height-wall_y-ay)
    wx, wy = np.maximum(0., 1-wall_dx/245), np.maximum(0., 1-wall_dy/245)
    total += .46*(wx*wx+wy*wy) + 1.3*wx*wy + .09*TURN
    return total.reshape(9, 9)


def continuation_costs(costs):
    if costs is None:
        return None
    safe = np.partition(costs, 2, axis=1)
    # Prefer a route with backup exits to a single narrow gap.
    return .87*safe[:, :2].min(axis=1) + .13*safe[:, 2]


def route_costs(state, measured=None):
    return continuation_costs(route_matrix(state, measured))


def pillar_charge(state):
    """Is a committed elite crossing our position inside a delayed ring?"""
    warnings = state.get("attack_indicators") or ()
    if not 8 <= len(warnings) <= 32:
        return False
    player = state["player"]
    px, py = vec(player["position"])
    for e in state.get("enemies") or ():
        if (not (e.get("is_boss") or e.get("is_elite")) or e.get("dead")
                or not e.get("position") or not committed_dash(e)):
            continue
        x, y = vec(e["position"])
        vx, vy = vec(e["velocity"])
        t = ((px-x)*vx + (py-y)*vy) / (vx*vx+vy*vy)
        reach = (e.get("radius") or 40) + (player.get("radius") or 21)
        if 0 < t <= .36 and hypot(x+t*vx-px, y+t*vy-py) < reach+54:
            return all(w.get("shape") == "circle" and "pillar" in w.get("id", "")
                       and w.get("position") and not w.get("active")
                       and .16 <= (w.get("time_to_activate") or 0) <= .85
                       and hypot(*vec(w.get("velocity"))) < 1 for w in warnings)
    return False


def pillar_turn(state, routes, clearance, selected, previous, blocked, interval_ms):
    """Allow a short turn inside the ring if a held sidestep would hit it.

    Check both segments of each route against every pillar even before
    activation. Account for the previous input and leave room to brake.
    The caller replans at the next observation, just as for other routes.
    """
    if routes is None:
        return None
    lag, ux, uy = input_lead(state, previous, interval_ms)
    player = state["player"]
    origin = np.array(vec(player["position"]))
    speed = max(150., float((state.get("combat") or {}).get("move_speed") or 300))
    start = origin + lag*np.array((ux, uy))
    warnings = state["attack_indicators"]
    pillars = np.array([vec(w["position"]) for w in warnings])
    reach = np.array([w.get("radius") or 40 for w in warnings]) + (player.get("radius") or 21)
    margin = reach + max(32., .08*speed)
    if np.any(np.linalg.norm(pillars-origin, axis=1) < margin+lag*speed):
        return None
    arena = state.get("arena") or {}
    bounds = np.array([arena.get("width") or 2048, arena.get("height") or 1536])
    allowed = clearance >= max(9., .018*speed)
    turn = sum(dt for dt, _ in ROUTE_STEPS[:2])
    for direction, seconds in ((FIRST, turn), (SECOND, ROUTE_HORIZON-turn)):
        # Directions are normalized or zero for braking.
        delta = pillars[None, :, :] - start
        along = np.clip((delta*direction[:, None, :]).sum(axis=2), 0., speed*seconds)
        near = delta - along[:, :, None]*direction[:, None, :]
        allowed &= ((near*near).sum(axis=2) >= margin**2).all(axis=1)
        start = start + (speed*seconds*direction)[:, None, :]
        allowed &= (np.minimum(start, bounds-start) >= 38).all(axis=(1, 2))
    possible = allowed.reshape(9, 9)
    for a in blocked:
        possible[int(a), :] = possible[:, int(a)] = False
    if not possible.any():
        return None
    cost = np.where(possible, routes, np.inf).min(axis=1)
    cost[selected] -= .25
    if previous is not None:
        cost += .22*(1. - DIRECTIONS @ DIRECTIONS[int(previous)])
    return int(cost.argmin())


def short_sidestep(state, routes, costs, warning, selected, previous=None, *, interval_ms=0.):
    """Escape an incoming shot while staying inside a delayed pillar ring.

    A held input can cross the ring even when a short move is safe. Only
    consider a turn with an explicit safe braking route. Check the entire
    segment against every pillar, including latency and a stopping margin.
    """
    warnings = state.get("attack_indicators") or ()
    if (routes is None or len(warnings) < 8 or warning[0] > 0
            or costs[selected] < .60 or np.min(costs[warning <= .05]) < .60):
        return None
    if not all(w.get("shape") == "circle" and "pillar" in w.get("id", "")
               and w.get("position") and not w.get("active")
               and .22 <= w.get("time_to_activate", 0) <= .85
               and hypot(*vec(w.get("velocity"))) < 1 for w in warnings):
        return None
    player = state["player"]
    lag, ux, uy = input_lead(state, previous, interval_ms)
    start = np.array(vec(player["position"])) + lag * np.array((ux, uy))
    speed = state.get("combat", {}).get("move_speed") or 300
    reach = max(16., float(player.get("radius") or 21))
    position = np.array([vec(w["position"]) for w in warnings]) - start
    margin = np.array([w.get("radius") or 40 for w in warnings]) + reach + 46.
    # First input for 170 ms, then brake. Allow for one extra input tick.
    for a in np.argsort(routes[:, 0]):
        if a == 0 or routes[a, 0] >= min(.75, costs[selected] - .25):
            continue
        along = np.clip(position @ DIRECTIONS[a], 0., .22 * speed)
        gap = np.linalg.norm(position - along[:, None] * DIRECTIONS[a], axis=1)
        if np.all(gap >= margin):
            return int(a)
    return None


def indirect_attacks(state):
    """These builds don't need to bring a handheld weapon up to a boss."""
    combat = state.get("combat") or {}
    character = combat.get("character_id")
    if character in {"character_bull", "character_pacifist", "character_beast_master"}:
        return True
    if (character == "character_cyborg" and state.get("turrets")
            and approach_style(combat, state.get("wave") or {}) == "turrets"):
        return True
    if combat.get("ranged_count"):
        return False
    if any(w.get("id", "").startswith(("weapon_screwdriver", "weapon_plank"))
           for w in combat.get("weapons", ())):
        return False
    if character in {"character_engineer", "character_streamer", "character_technomage"}:
        return True
    if character == "character_arms_dealer" and approach_style(combat, state.get("wave") or {}) == "turrets":
        return True
    # Old normally carries a shotgun. On the workshop route, wrenches
    # place turrets and swinging them at an elite is an unnecessary risk.
    return character == "character_old" and bool(combat.get("melee_count"))


def melee_loadout(state):
    """Use swing reach for melee-only fighters, excluding defensive tools."""
    combat = state.get("combat") or {}
    if not combat.get("melee_count") or combat.get("ranged_count") or indirect_attacks(state):
        return False
    character = combat.get("character_id")
    if character == "character_demon":
        return True
    from brotato_ai.ui.roster import PROFILES
    return character in PROFILES


RHINO_SPEED = 1250.  # observed peak on Streamer wave 12, not a guaranteed bound


def rhino_threat(state):
    """Return the nearest Rhino inside the distance for a delayed sidestep."""
    combat = state.get("combat") or {}
    if combat.get("character_id") != "character_streamer":
        return None
    player = state.get("player") or {}
    if not player.get("position"):
        return None
    px, py = vec(player["position"])
    speed = max(150., combat.get("move_speed") or 300.)
    best = None
    for e in state.get("enemies", ()):
        if (e.get("id") != "rhino" or e.get("dead") or not e.get("position")
                or not e.get("is_charging") or not (e.get("is_elite") or e.get("is_boss"))):
            continue
        ex, ey = vec(e["position"])
        radius = (player.get("radius") or 21.) + (e.get("radius") or 40.)
        # Starting at rest, a lateral move clears by d*u/hypot(u,v).
        # Allow 0.10 s for a new observation and input plus a 12-unit buffer.
        limit = .10*RHINO_SPEED + (radius + 12.)*hypot(1., RHINO_SPEED/speed)
        distance = hypot(px-ex, py-ey)
        if distance < limit and (best is None or distance < best[0]):
            best = distance, e, speed
    return best


def rhino_turn(state, threat, risks, costs, routes, blocked, selected, previous, interval_ms):
    """Move across a possible upcoming dash while the elite is still slow."""
    distance, enemy, speed = threat
    if (routes is None or distance <= 1. or state.get("attack_indicators")
            or hypot(*vec(enemy.get("velocity"))) >= 490.):
        return None
    lag, vx, vy = input_lead(state, previous, interval_ms)
    p = np.array(vec(state["player"]["position"]))
    away = (p - vec(enemy["position"])) / distance
    coast = lag*np.array((vx, vy))
    area = state.get("arena") or {}
    bounds = np.array([area.get("width") or 2048., area.get("height") or 1536.])
    velocity = speed*DIRECTIONS
    # Stay off the boundary through the initial turn. Prefer exits with
    # a larger minimum separation if a dash were aimed at this snapshot.
    future = p + coast + .25*velocity
    room = np.minimum(future, bounds-future).min(axis=1)
    # Geometry includes the spacing penalty around the elite. At 208
    # units every heading cost at least 1.0 even with a clear swept turn.
    # Keep the path veto and do not increase the selected geometry cost.
    safe = np.array([a not in blocked and risks[a].indicator <= 0 and risks[a].projectile_total < .02
                     and risks[a].enemy_path < .10 and risks[a].enemy <= risks[selected].enemy + .02
                     for a in range(9)])
    safe &= (room >= 85.) & (costs < min(.54, costs.min()+.25))
    safe &= (routes[:, 1:] < .65).sum(axis=1) >= 2
    safe[0] = False
    if not safe.any():
        return None
    displacement = (distance-RHINO_SPEED*lag)*away + coast
    relative = velocity - RHINO_SPEED*away
    closest = np.clip(-(relative @ displacement) / np.maximum(1.e-6, (relative*relative).sum(axis=1)), 0., .54)
    separation = np.linalg.norm(displacement + closest[:, None]*relative, axis=1)
    # Maintain a lateral heading through successive observations. The
    # penalties are in arena units, capped at roughly one step of inertia.
    continuity = DIRECTIONS @ np.array([vx, vy]) / 60
    score = separation + continuity - 45.*costs
    return int(np.where(safe, score, -np.inf).argmax())


def safe_stop(state, risks, routes, *, interval_ms=0.):
    """Let a Soldier fire, or a Streamer earn materials, in a clear lane."""
    combat = state.get("combat", {})
    character = combat.get("character_id")
    if character not in {"character_soldier", "character_streamer"}:
        return False
    if risks[0].indicator > 0 or risks[0].projectile_total > .05*RISK_APPETITE or state.get("attack_indicators"):
        return False
    if character == "character_soldier":
        # Reposition while every gun is cooling down. For a shotgun, allow
        # one more observation interval plus three steps of input latency.
        # Use the last combat cadence only, excluding the shop transition.
        guns = combat.get("weapons", ())
        prime = .21
        if guns and all("double_barrel_shotgun" in w.get("id", "") for w in guns):
            hz = state.get("physics_hz") or 60
            interval = interval_ms if 0 < interval_ms < 150 else 1000/24
            prime = min(9, max(6, ceil(interval*hz/1000)+3)) / hz
        if (guns and all(w.get("cooldown_seconds") is not None for w in guns)
                and not any(ready_by(w, prime) for w in guns)):
            return False
        p = vec(state["player"]["position"])
        reach = attack_reach(combat, 350.)
        if not any(e.get("position") and not e.get("dead")
                   and hypot(*(np.subtract(vec(e["position"]), p))) <= reach
                   for e in state.get("enemies", ())):
            return False
        # Leave time to dodge after a short burst.
        return routes is None or routes[0].min() < .34*RISK_APPETITE
    wave = state.get("wave", {})
    if wave.get("number") == 20 or wave.get("time_left", 0) < 3 or rhino_threat(state):
        return False
    if len(state.get("enemies", [])) >= 12:
        # Several distant bodies do not by themselves end stationary
        # income. The arrival of a close pack or a projectile does.
        center = np.array(vec(state["player"]["position"]))
        if routes is None or any(hypot(*(vec(e.get("position"))-center)) < 240/RISK_APPETITE
                                 for e in state["enemies"] if not e.get("dead")):
            return False
    return routes is None or routes[0, 0] < .18*RISK_APPETITE


def covered_pickup(state, target, chosen, risks, costs, blocked, lag):
    """Keep a short Technomage collection trip inside one support disk.

    The current point, coast, projected step and material must fit in the
    same disk. Convexity covers the segments between those points. This
    measures proximity, not whether a turret is ready or can hit an enemy.
    Recheck the motion risks and selected target on every observation.
    """
    if not chosen or chosen in blocked or target is None:
        return False
    combat = state.get("combat") or {}
    if combat.get("character_id") != "character_technomage":
        return False
    posts = state.get("turrets") or ()
    wave, player = state.get("wave") or {}, state["player"]
    if (not posts or wave.get("number") == 20 or (wave.get("time_left") or 0) <= 6
            or state.get("attack_indicators") or not player.get("max_health")
            or player.get("health", 0) < .75*player["max_health"]):
        return False
    r = risks[chosen]
    if (r.indicator > 0 or r.enemy+r.enemy_path >= .05 or r.projectile_total >= .02
            or r.boundary_total >= .05 or r.total >= .36
            or costs is not None and costs[chosen] >= .18):
        return False
    p = np.array(vec(player["position"]))
    dt, vx, vy = lag
    coast = p + dt*np.array([vx, vy])
    speed = combat.get("move_speed") or 300.
    displacement = np.asarray(target)-coast
    distance = hypot(*displacement)
    if not 12 < distance <= .75*speed or displacement @ DIRECTIONS[chosen] < .90*distance:
        return False
    for e in state.get("enemies", ()):
        if e.get("dead") or not e.get("position"):
            continue
        if e.get("is_elite") or e.get("is_boss") or e.get("boss_roster"):
            return False
        offset = vec(e["position"])-coast
        closest = offset-displacement*np.clip((offset @ displacement)/distance**2, 0., 1.)
        if hypot(*closest) < 260:
            return False
    step = coast + DIRECTIONS[chosen]*min(distance, .17*speed)
    path = np.array([p, coast, step, target])
    return any(np.max(np.linalg.norm(path-vec(t), axis=1)) <= 320 for t in posts)


def structure_route(state, risks, costs):
    """Walk to a cluster of overlapping turret ranges on a clear route."""
    combat = state.get("combat") or {}
    char = combat.get("character_id")
    if char not in ("character_streamer", "character_technomage"):
        return None
    wave = state.get("wave") or {}
    player = state["player"]
    posts = state.get("turrets") or ()
    if (not posts or wave.get("number") == 20 or (wave.get("time_left") or 0) < 6
            or state.get("attack_indicators") or player.get("health", 0) < .68*player.get("max_health", 1)
            or any(e.get("is_elite") or e.get("is_boss") or e.get("boss_roster")
                   for e in state.get("enemies", ()))):
        return None
    p = np.array(vec(player["position"]))
    arena = state.get("arena") or {}
    size = np.array([arena.get("width") or 2048., arena.get("height") or 1536.])
    stations = np.array([vec(t) for t in posts])
    # Search each group's centroid as well as each individual turret.
    neighbors = np.linalg.norm(stations - stations[:, None], axis=2) < 455
    centers = (neighbors @ stations) / neighbors.sum(axis=1)[:, None]
    spots = np.vstack((p, centers, stations))
    walls = np.minimum(spots, size-spots).min(axis=1)
    travel = np.linalg.norm(spots-p, axis=1) / max(150., combat.get("move_speed") or 300)
    gap = np.linalg.norm(spots[:, None] - stations, axis=2)
    score = np.clip((435.-gap)/235., 0., 1.).sum(axis=1)
    score -= .22 * travel + 2. * np.clip(1.-walls/260, 0., 1.)
    index = int(score.argmax())
    if score[index] <= score[0]+.5 or walls[index] < 135.:
        return None
    return clear_approach(spots[index]-p, combat, risks, costs, 0.)


def tower_benefit(points, posts):
    towers = np.array([vec(t) for t in posts])
    gap = np.linalg.norm(points[..., None, :] - towers, axis=-1)
    coverage = np.clip((435.-gap)/235., 0., 1.).sum(axis=-1)
    return np.log1p(coverage) - gap.min(axis=-1)/600.


def tower_cross(state, risks, costs, previous, interval_ms, blocked):
    """Take a path back to covering fire before reaching a second wall.

    Price ordinary bodies on the crossing, including the cost of
    crossing more than one. Don't assume immunity or future healing.
    A turn out of a wall can be worth one hit if it buys enough room
    to avoid a prolonged sequence of contacts outside turret range.
    """
    posts = state.get("turrets") or ()
    enemies = state.get("enemies") or ()
    if (not posts or len(enemies) < 14 or costs is None or state.get("attack_indicators")
            or (state.get("wave") or {}).get("number") == 20):
        return None
    player, combat = state["player"], state["combat"]
    speed = max(150., combat.get("move_speed") or 300.)
    area = state.get("arena") or {}
    bounds = np.array([area.get("width") or 2048., area.get("height") or 1536.])
    lag, vx, vy = input_lead(state, previous, interval_ms)
    start = np.array(vec(player["position"])) + lag*np.array([vx, vy])
    room = np.minimum(start, bounds - start).min()
    hp = player.get("health") or 0
    if room > .54*speed + 45 or hp <= 0:
        return None
    armor = (combat.get("hud_stats") or {}).get("armor", 0)
    bodies = []
    for e in enemies:
        if e.get("dead") or not e.get("position"):
            continue
        x, y = vec(e["position"])
        u, v = vec(e.get("velocity"))
        dist = hypot(x-start[0], y-start[1])
        major = e.get("is_elite") or e.get("is_boss") or e.get("boss_roster")
        if major and dist < 540:
            return None
        radius = (player.get("radius") or 21.) + (e.get("radius") or 25.)
        if dist > radius + (.44+lag)*(speed+hypot(u, v)):
            continue
        price = hit_price(e, armor)
        if major or e.get("is_charging") or e.get("is_attacking") or price <= 0:
            price = hp
        bodies.append((x+lag*u, y+lag*v, u, v, radius, price))
    if len(bodies) < 2:
        return None
    velocity = speed*DIRECTIONS
    end = start + .44*velocity
    gain = np.minimum(end, bounds-end).min(axis=1) - room
    allowed = np.array([i not in blocked and risks[i].indicator <= 0
                        and risks[i].projectile_total <= .05*RISK_APPETITE for i in range(9)])
    allowed &= gain > .15*speed
    if not allowed.any():
        return None
    actors = np.asarray(bodies)
    offset = actors[:, :2] - start
    motion = actors[:, 2:4] - velocity[:, None]
    closest = np.clip(-(offset*motion).sum(axis=-1) /
                      np.maximum(1., (motion*motion).sum(axis=-1)), 0., .44)
    swept = np.linalg.norm(offset + closest[..., None]*motion, axis=-1) - actors[:, 4]
    landing = np.linalg.norm(offset + .44*motion, axis=-1) - actors[:, 4]
    spend = (swept <= 3.) @ actors[:, 5]
    allowed &= (spend < hp) & (spend <= .12*RISK_APPETITE*hp) & (landing.min(axis=1) > 10)
    if not allowed.any():
        return None
    # Log cost keeps one short paid crossing comparable to pulling a
    # whole pack away from a corner. The HP limit above remains hard.
    score = RISK_APPETITE * (tower_benefit(end, posts) + gain/(.44*speed))
    score -= np.log1p(costs) + 4.*spend/hp + .32*np.maximum(0., 1.-landing/125).sum(axis=1)
    if previous:
        score += .34*(DIRECTIONS @ DIRECTIONS[int(previous)])
    return int(np.where(allowed, score, -np.inf).argmax())


def tower_lane(state, risks, routes, costs, previous, interval_ms, blocked):
    """When a stop fails, move the chase across live turret positions.

    Score both the near turn and the location after a sustained move.
    Use local support and distance to the next tower in place of an
    arena-centered ellipse. Only the first input is sent to the game.
    """
    posts = state.get("turrets") or ()
    wave = state.get("wave") or {}
    if (not posts or routes is None or wave.get("number") == 20
            or (wave.get("time_left") or 0) < 3 or state.get("attack_indicators")
            or rhino_threat(state)):
        return None
    speed = max(150., state["combat"].get("move_speed") or 300.)
    lag, vx, vy = input_lead(state, previous, interval_ms)
    start = np.array(vec(state["player"]["position"])) + lag*np.array([vx, vy])
    area = state.get("arena") or {}
    bounds = np.array([area.get("width") or 2048., area.get("height") or 1536.])
    steps = speed * DIRECTIONS
    points = start + np.array([.17, .44])[:, None, None] * steps
    room = np.minimum(points, bounds - points).min(axis=(0, 2))
    feasible = np.array([i not in blocked and risks[i].indicator <= 0
                         and risks[i].projectile_total <= .05*RISK_APPETITE for i in range(9)])
    feasible &= (room > 48.) & (costs < .65*RISK_APPETITE)
    feasible &= (routes[:, 1:] < .85*RISK_APPETITE).sum(axis=1) >= 2
    feasible[0] = False
    if not feasible.any():
        return None
    benefit = tower_benefit(points, posts)
    score = RISK_APPETITE*(.35*benefit[0] + .65*benefit[1]) - costs
    score -= np.maximum(0., 1.-room/160.)**2
    if previous:
        score += .16*(DIRECTIONS @ DIRECTIONS[int(previous)])
    return int(np.where(feasible, score, -np.inf).argmax())


def hold_ground(state, risks, routes, costs):
    """Pick a defensible position for area damage, pets and structures."""
    combat = state.get("combat") or {}
    char = combat.get("character_id")
    if char not in ("character_beast_master", "character_artificer", "character_technomage"):
        return None
    wave, player = state.get("wave") or {}, state["player"]
    enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    if (wave.get("number") == 20 or (wave.get("time_left") or 0.) <= 6 or state.get("attack_indicators")
            or len(enemies) > 28 or any(e.get("is_boss") or e.get("is_elite")
                                       or e.get("boss_roster") for e in enemies)):
        return None
    hp = player.get("health", 0)/max(1, player.get("max_health") or 0)
    pos = np.asarray(vec(player["position"]))
    bounds = state.get("arena") or {}
    center = .5 * np.asarray([bounds.get("width") or 2048., bounds.get("height") or 1536.])
    near = min((hypot(*(vec(e["position"])-pos)) for e in enemies), default=2000.)
    quiet = (near >= 240 and risks[0].enemy_total < .05 and risks[0].indicator <= 0
             and risks[0].projectile_total < .015 and risks[0].boundary_total < .03
             and (routes is None or routes[0, 0] < .10 and (routes[0] < .4).sum() >= 3))
    if char == "character_technomage":
        support = sum(hypot(*(vec(t)-pos)) <= 320 for t in state.get("turrets", ()))
        if hp >= .75 and quiet and support >= 3 and near < 470:
            return 0, "turret_hold"
        return None
    goal, reason = center, "center"
    if char == "character_beast_master":
        items = combat.get("tactic_items") or {}
        established = items.get("pets", 0) >= 15 and hp >= .8
        options = []
        for pet in combat.get("aura_pets", ()):
            kind = pet.get("id")
            if (kind not in ("doc_moth", "catling_gun") or not items.get("item_"+kind)
                    or not pet.get("position")):
                continue
            p = np.array(vec(pet["position"]))
            dist = np.linalg.norm(p - pos)
            if dist > 630 or np.minimum(p, center*2-p).min() < 140:
                continue
            # Prefer healing when injured. The actual aura size is not
            # observed, so follow the pet without assuming a buff is active.
            weight = 200 if kind == "doc_moth" and hp < .85 else 0
            options.append((dist-weight+.15*np.linalg.norm(p-center), p))
        if options:
            goal, reason = min(options, key=lambda p: p[0])[1], "aura"
        elif not established:
            return None
        if np.linalg.norm(goal-pos) <= (140 if reason == "aura" else 220):
            return (0, "pet_hold") if established and quiet and near < 500 else None
    else:
        # Explosions can clear packs on every side from the center. Don't
        # walk into a nearby group just to get closer to the arena midpoint.
        if (hp < .77 or near < 285 or not combat.get("ranged_count")
                or np.linalg.norm(center-pos) <= 335):
            return None
    if hp < .50 or near < 190:
        return None
    step = clear_approach(goal-pos, combat, risks, costs, 0.)
    return (step, reason) if step is not None else None


def axe_sweep(state, selected):
    """Approach a group at the edge of swing reach, then pass across it.

    Aim at future enemy positions so we can also catch a fleeing shooter.
    Give the coin tracker priority after a kill and while the axe cools.
    The swept contact and telegraph costs still govern this turn.
    """
    combat = state["combat"]
    p = np.asarray(vec(state["player"]["position"]))
    reach = max(115., float(combat.get("weapon_range") or 150))
    enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    if not enemies:
        return None
    dt = .2
    points = np.array([np.asarray(vec(e["position"])) + dt*np.asarray(vec(e.get("velocity")))
                       for e in enemies])
    paths = p + dt * (combat.get("move_speed") or 300) * DIRECTIONS
    ds = np.linalg.norm(paths[:, None] - points, axis=2)
    # A little space on approach leaves room to turn while the swing travels.
    near = ds.min(axis=1)
    score = 1.25 * (np.maximum(0., near-.90*reach) / 75)
    score -= .52 * np.minimum(4., np.clip((reach + 28 - ds) / 58, 0., 1.).sum(axis=1))
    score -= score.min()
    if not any(w.get("ready") for w in combat.get("weapons", ())):
        score *= .38
    if any(m.get("position") and np.linalg.norm(p - vec(m["position"])) < 160
           for m in state.get("pickups", ())):
        score *= .45
    return score - .56 * (DIRECTIONS @ DIRECTIONS[selected])


def closing_pass(state, costs, risks):
    """At high health, favor a short pass across a pile before the shop."""
    wave = state.get("wave") or {}
    if (not 0 < (wave.get("time_left") or 0) <= 10 or not 1 <= wave.get("number", 0) < 20
            or len(state.get("pickups") or ()) < 3):
        return None
    p, combat = state["player"], state.get("combat") or {}
    hp, cap = p.get("health", 0), p.get("max_health") or 1
    early = wave["time_left"] > 5 or hp < 24
    if (hp < .8*cap
            or combat.get("character_id") in ("character_wounded", "character_bull")
            or any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster")
                   for e in state.get("enemies", ()))):
        return None
    pos = np.asarray(vec(p["position"]))
    if early:
        # Full health was only 14 on Artificer waves 4 and 5. Price the
        # nearest risks explicitly instead of requiring an impossible 24.
        if (combat.get("character_id") not in ("character_artificer", "character_vagabond",
                                              "character_king", "character_generalist", "character_jack")
                or wave["number"] > 10 or hp < .9*cap or state.get("attack_indicators")):
            return None
        armor = combat.get("armor") or 0
        for e in state.get("enemies", ()):
            if e.get("dead"):
                continue
            if not e.get("position") or not e.get("contact_damage"):
                return None
            dist = hypot(*(np.subtract(vec(e["position"]), pos)))
            if dist < 175 or (dist < 600 and hp <= hit_price(e, armor)):
                return None
    drops = [d for d in state["pickups"]
             if d.get("category") == "material" and d.get("position")]
    if len(drops) < 3:
        return None
    delta = np.asarray([vec(d["position"]) for d in drops]) - pos
    dist = np.linalg.norm(delta, axis=1)
    horizon = min(ROUTE_HORIZON if early else .42, wave["time_left"])
    length = horizon*(combat.get("move_speed") or 300)
    nearby = (dist >= 35.) & (dist < length+115. if early else dist < 315.)
    delta = delta[nearby]
    if len(delta) < 3:
        return None
    # Score the whole path to the pile, not just the farthest coin.
    ahead = DIRECTIONS @ delta.T
    along = np.clip(ahead, 0., length)
    gap = np.linalg.norm(delta - DIRECTIONS[:, None, :]*along[:, :, None], axis=2)
    values = (np.sqrt([min(10., max(1., d.get("material_value") or 1.))
                       for d in drops])[nearby] if early else 1.)
    gain = (np.clip(1. - gap/115., 0., 1.) * (ahead > 24.) * values).sum(axis=1)
    lane = np.array([risks[i].indicator <= 0 and risks[i].projectile_total < .045
                     and risks[i].boundary_total < .06 for i in range(9)])
    if costs is not None:
        lane &= costs < .65
    if early:
        # Ranged spacing is a preference. Only geometry and the path
        # forecast describe a possible collision.
        lane &= np.array([risks[i].enemy + risks[i].enemy_path < .10 and risks[i].projectile_total < .01
                          for i in range(9)])
        if costs is not None:
            lane &= costs < .30
        if lane[1:].sum() < 2:
            return None
    bonus = np.clip((gain - .75)*.76, 0., 1.85)*lane
    return -bonus if bonus.max() > .2 else None


def pack_pass(state, costs, warning, risks):
    """Reward moving into range of several enemies on an open flank."""
    player, combat = state["player"], state["combat"]
    enemies = state.get("enemies") or ()
    if (len(enemies) < 5 or player.get("health", 0) < max(20, .8*player.get("max_health", 1))
            or not any(w.get("ready") for w in combat.get("weapons", ()))
            or any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies)):
        return 0.
    reach = min(240., max(105., combat.get("weapon_range") or 150.))
    dt = .17
    pos = np.asarray(vec(player["position"]))
    paths = pos + dt*(combat.get("move_speed") or 300)*DIRECTIONS
    pack = [vec(e["position"]) + dt*np.asarray(vec(e.get("velocity")))
            for e in enemies if e.get("position") and not e.get("dead")]
    if len(pack) < 3:
        return 0.
    d = np.linalg.norm(paths[:, None] - pack, axis=2)
    hits = np.clip((reach + 16. - d)/38., 0., 1.).sum(axis=1)
    open_lane = (costs <= .42) & (warning <= 0) & (d.min(axis=1) >= 72)
    open_lane &= np.array([risks[a].projectile_total < .08 and risks[a].boundary_total < .08
                           for a in range(9)])
    open_lane[0] = False
    # This can tip a turn between safe lanes, not outweigh a contact or
    # reverse through a horde. Single targets already have an approach.
    return open_lane * np.clip((hits - 1.2) * .36, 0., 1.16)


def axe_boss_pass(state, selected, contact, warning, steering):
    """Keep the selected escape unless a closer, clear pass is available.

    The axe attacks an enemy near the player. A wide orbit behind a screen
    of small enemies seldom hits an elite. Compare the next turn with the
    moving target and try to reach it before the pack catches up.
    """
    player = state["player"]
    if (player.get("health", 0) < .54 * player.get("max_health", 1)
            or contact[selected] > 1.2 or warning[selected] > 0):
        return selected
    enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    targets = [e for e in enemies if e.get("boss_roster") or e.get("is_elite") or e.get("is_boss")]
    if not targets or len(enemies) >= 38:
        return selected
    origin = np.asarray(vec(player["position"]))
    target = min(targets, key=lambda e: hypot(*(origin - vec(e["position"]))))
    velocity = np.asarray(vec(target.get("velocity")))
    if np.linalg.norm(velocity) >= 600:
        return selected
    dt = .19
    combat = state["combat"]
    reach = combat.get("weapon_range") or 200
    radius = (target.get("radius") or 50) + (player.get("radius") or 21)
    # Keep short weapons within striking distance on a clear pass.
    # Never tighten the turn through a large hitbox.
    floor = max(110., radius + 37.) if reach < 160 else max(128., radius + 37.)
    ideal = max(floor, min(195., max(min(139., .91*reach), .64*reach)))
    paths = origin + DIRECTIONS * (combat.get("move_speed") or 300) * dt
    distance = np.linalg.norm(paths - (vec(target["position"]) + dt*velocity), axis=1)
    if distance[selected] <= ideal + 12:
        return selected
    arena = state.get("arena", {})
    bounds = np.array([arena.get("width") or 2048, arena.get("height") or 1536])
    wall = np.minimum(paths, bounds - paths).min(axis=1)
    safe = (contact <= min(.91, contact[selected] + .17)) & (warning <= 0)
    safe &= (wall >= 128) & (distance >= max(floor, ideal - 28))
    safe &= ((DIRECTIONS @ DIRECTIONS[selected]) >= -.01)
    safe[0] = False
    safe[selected] = True
    penalty = 1.45 * np.maximum(0., distance - ideal) / 86.
    others = [vec(e["position"]) + dt*np.asarray(vec(e.get("velocity")))
              for e in enemies if e is not target]
    if others:
        closest = np.linalg.norm(paths[:, None] - others, axis=2).min(axis=1)
        penalty += .53 * np.clip((distance - closest - 25)/85, 0., 1.5)
    best = int(np.where(safe, steering + penalty, np.inf).argmin())
    return best if distance[best] + 11 < distance[selected] else selected


def firing_lane(state, bosses, position, side):
    """Turn around the nearest boss at the current loadout's working range."""
    if indirect_attacks(state):
        return None
    player = state["player"]
    center = np.array(position)
    target = min(bosses, key=lambda e: hypot(*(
        center - vec(e.get("position")))))
    velocity = np.array(vec(target.get("velocity")))
    # A committed dash is better handled as a moving hazard. Don't try to
    # follow its instantaneous position through the player.
    if np.linalg.norm(velocity) > 630:
        return None
    delta = center - vec(target["position"]) - .12*velocity
    distance = max(1., np.linalg.norm(delta))
    unit = delta/distance
    combat = state.get("combat") or {}
    reach = attack_reach(combat, 400.)
    ideal = min(375., max(250., .70*reach))
    style = approach_style(combat, state.get("wave") or {})
    if style in ("snipe", "isolate", "pierce"):
        ideal = min(690., max(260., .8*reach))
    if player.get("health", 1) < .45 * player.get("max_health", 1):
        # Retain the outward turn at close range but don't chase the boss
        # just to get back into firing range while recovering.
        if distance > ideal:
            return None
    elif melee_loadout(state):
        ideal = min(255., max(149., .83*reach))
        if reach < 160 and player.get("health", 0) >= .7 * player.get("max_health", 1):
            radius = (target.get("radius") or 50) + (player.get("radius") or 21)
            ideal = max(110., radius + 37., .91*reach)
    tangent = side*np.array([-unit[1], unit[0]])
    correction = np.clip((ideal-distance)/125., -1.8, 2.)
    heading = tangent + correction*unit
    return heading / max(.1, np.linalg.norm(heading))


def maintain_range(state, selected, contact, warning):
    """Refine an already safe turn to keep auto-fire on an elite.

    A straight line to the boss is often blocked by a cheaper target. Favor
    turns that keep other enemies behind us and the boss inside the weapon
    circle. Yield completely in a dense crowd, on low HP or during a dash.
    """
    player = state["player"]
    enemies = state.get("enemies") or ()
    if (indirect_attacks(state) or len(enemies) >= 40 or contact[selected] >= 1.5 or warning[selected] > 0
            or player.get("health", 0) < .6 * player.get("max_health", 1)):
        return selected
    bosses = [e for e in enemies if e.get("position") and not e.get("dead")
              and (e.get("boss_roster") or e.get("is_boss") or e.get("is_elite"))]
    if not bosses:
        return selected
    origin = np.asarray(vec(player["position"]))
    target = min(bosses, key=lambda e: hypot(*(origin - vec(e["position"]))))
    if hypot(*vec(target.get("velocity"))) >= 630:
        return selected
    combat = state.get("combat") or {}
    radius = attack_reach(combat, 400.)
    dt = .18
    paths = origin + DIRECTIONS * (combat.get("move_speed") or 300) * dt

    def project(e):
        return np.asarray(vec(e["position"])) + dt * np.asarray(vec(e.get("velocity")))

    distance = np.linalg.norm(paths - project(target), axis=1)
    if distance[selected] <= .73 * radius:
        return selected
    outsiders = [project(e) for e in enemies if e is not target and e.get("position") and not e.get("dead")]
    cost = contact - .75 * (DIRECTIONS @ DIRECTIONS[selected])
    cost += 1.5 * np.clip((distance - .73*radius) / 145., 0., 2.1)
    if outsiders:
        other = np.linalg.norm(paths[:, None] - outsiders, axis=2).min(axis=1)
        cost += .8 * np.clip((distance - other - 40.) / 100., 0., 1.5)
    safe = (contact <= contact[selected]+.10) & (warning <= 0)
    # Never reverse through a pack to get a shot. Leave the chosen escape
    # alone unless the new route offers a closer pass within the same turn.
    safe &= (DIRECTIONS @ DIRECTIONS[selected]) >= -.01
    safe &= distance >= max(175., .51 * radius)
    safe[0] = False
    safe[selected] = True
    best = int(np.where(safe, cost, np.inf).argmin())
    return best if distance[best]+5 < distance[selected] else selected


def corner_pressure(px, py, width, height, speed):
    """Penalize running out of room on two walls at once in a dense pack."""
    dx, dy = (DIRECTIONS * min(295., max(180., .49*speed))).T
    x = np.maximum(0., np.minimum(px + dx, width - px - dx))
    y = np.maximum(0., np.minimum(py + dy, height - py - dy))
    room = np.hypot(x, y)
    radius = min(575., min(width, height) * .38)
    return 4.25 * np.maximum(0., 1. - room/max(1., radius))**1.4


def recovery_lap(state):
    """Break off a melee pass until health or damage has recovered."""
    combat = state.get("combat") or {}
    char = combat.get("character_id")
    if char not in ("character_masochist", "character_lich", "character_brawler"):
        return False
    player = state["player"]
    hp, cap = player.get("health"), player.get("max_health")
    if not cap or not hp:
        return False
    if hp < (.65 if char == "character_brawler" else .52)*cap:
        return True
    if closing_burst(state):
        return True
    if char != "character_masochist" or (combat.get("hud_stats") or {}).get("percent_damage", 0) >= -20:
        return False
    # A pursuer wave can open while Scissors still deal four damage.
    # Even perfect hits won't clear a path through healthy pursuers before
    # a second contact. Take a longer turn while they trail behind instead.
    enemies = state.get("enemies", ())
    dps = sum(direct_rate(w) for w in combat.get("weapons", ()))
    return sum(e.get("id") == "pursuer" and not e.get("dead")
               and (e.get("health") or 0) > .45*dps for e in enemies) >= 3


class Orbit:
    """Maintain a direction around the arena while a large pack gives chase.

    Stopping as soon as all threats are outside contact range lets a horde
    close the remaining exits. Steer toward an ellipse inside the arena and
    commit to a turn until several consecutive decisions force a reversal.
    """
    def __init__(self):
        self.context = None
        self.motion = BulletMotion()
        self.clock = MovementClock()
        self.input_delay_s = None
        self.stop_exit = 0
        self.tactic = ""
        self.side = 1
        self.reverse = 0
        self.active = False
        self.recovering = False
        self.health_sample = None
        self.exit_turn = None
        self.routes_scored = False
        self.policy_costs = None
        self.trade_directions = set()

    def wall_exit(self, state, risks, costs):
        """Use the short recovery after a hit to leave a crowded wall."""
        combat = state.get("combat") or {}
        player = state["player"]
        now = state.get("published_at_ms")
        hp = player.get("health")
        character = combat.get("character_id")
        maximum = player.get("max_health")
        if (not character or character in ("character_bull", "character_sick", "character_vampire")
                or now is None or not hp or not player.get("position")):
            self.health_sample = self.exit_turn = None
            return None
        key = state.get("session"), state.get("wave", {}).get("number"), character, maximum
        last = self.health_sample
        self.health_sample = (key, now, hp)
        if not last or key != last[0] or not 0 < now - last[1] <= 115:
            self.exit_turn = None
            return None
        if self.exit_turn is not None:
            until, direction = self.exit_turn
            if now >= until:
                self.exit_turn = None
        if self.exit_turn is None:
            lost = last[2] - hp
            if lost < 2:
                return None
            # Entrepreneur reversed along the top wall after losing 3/12 HP
            # and was struck again 414 ms later. Only extend the Pacifist
            # escape to other builds on a substantial hit, never on HP costs.
            if character != "character_pacifist" and (
                    not maximum or lost < max(3, .15 * maximum)):
                return None
        enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
        if (costs is None or np.min(costs) < 2. or state.get("attack_indicators")
                or any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies)):
            self.exit_turn = None
            return None
        # Commit for at most 200 ms. Immediately yield to a newly opened
        # lane, a telegraph or a projectile.
        if self.exit_turn is not None:
            if risks[direction].indicator == 0 and risks[direction].projectile_total < .01:
                return direction
            self.exit_turn = None
            return None
        pos = np.array(vec(player["position"]))
        bounds = state.get("arena", {})
        size = np.array([bounds.get("width") or 2048, bounds.get("height") or 1536])
        if np.minimum(pos, size - pos).min() > 125 or len(enemies) < 4:
            return None
        pack = np.array([vec(e["position"]) for e in enemies])
        if np.count_nonzero(np.linalg.norm(pack - pos, axis=1) < 150) < 4:
            return None
        # Choose an inward lane with space beyond the immediate knot.
        end = pos + DIRECTIONS * min(245., .37 * (combat.get("move_speed") or 300))
        room = np.minimum(end, size - end).min(axis=1)
        distance = np.linalg.norm(end[:, None] - pack, axis=2)
        score = np.minimum(room, 175) - 35 * np.maximum(0., 1 - distance / 190).sum(axis=1)
        clear = np.array([not risks[a].indicator and risks[a].projectile_total < .01 for a in range(9)])
        score[(room < 95) | ~clear] = -np.inf
        score[0] = -np.inf
        direction = int(score.argmax())
        if not np.isfinite(score[direction]):
            return None
        self.exit_turn = (now + 200, direction)
        return direction

    def bias(self, state, previous):
        wave = state.get("wave", {})
        key = state.get("session"), wave.get("number")
        if key != self.context:
            self.context = key
            self.side, self.reverse, self.active = 1, 0, False
        enemies = state.get("enemies") or ()
        n = len(enemies)
        bosses = [e for e in enemies if e.get("position") and not e.get("dead")
                  and (e.get("is_elite") or e.get("is_boss") or e.get("boss_roster"))]
        pacifist = (state.get("combat") or {}).get("character_id") == "character_pacifist"
        self.recovering = recovery_lap(state)
        threshold = 4 if self.recovering else 7 if wave.get("is_horde") or pacifist else 19
        if n < max(2, threshold - (5 if self.active else 0)) and not bosses:
            self.active = False
            self.recovering = False
            return None
        px, py = vec(state["player"]["position"])
        w = state.get("arena", {}).get("width") or 2048
        h = state.get("arena", {}).get("height") or 1536
        rx, ry = w*.355, h*.325
        x, y = (px-w*.5)/rx, (py-h*.5)/ry
        norm = hypot(x, y)
        if norm < .04:
            x, y, norm = 0., -.04, .04
        ux, uy = x/norm, y/norm
        tangent = np.array([-rx*uy, ry*ux])
        tangent /= np.linalg.norm(tangent)
        if previous:
            along = DIRECTIONS[int(previous)] @ tangent
            if not self.active:
                self.side = -1 if along < 0 else 1
            self.reverse = self.reverse + 1 if along*self.side < -.47 else 0
            if self.reverse >= 5:
                self.side *= -1
                self.reverse = 0
        self.active = True
        radial = np.clip((1.-norm)*2.7, -1.75, 1.35)
        preferred = self.side*tangent + radial*np.array([ux, uy])
        preferred /= max(.1, np.linalg.norm(preferred))
        if bosses and n < 40:
            lane = firing_lane(state, bosses, (px, py), self.side)
            if lane is not None:
                weight = .86 if n < 19 else .61
                preferred = lane*weight + preferred*(1.-weight)
        forward = DIRECTIONS @ preferred
        bias = -1.12 * forward
        bias[0] += 1.10
        if n >= 30 or pacifist or self.recovering:
            speed = state.get("combat", {}).get("move_speed") or 300
            bias += (1.6 if pacifist else 1.) * corner_pressure(px, py, w, h, speed)
        if n >= 40 or self.recovering:
            # Turn before the exits close. Compare the number and proximity
            # of the pursuers on each side, even those beyond contact range.
            pack = np.array([vec(e["position"]) for e in enemies
                             if e.get("position") and not e.get("dead")])
            if pack.size:
                paths = (px, py) + DIRECTIONS*220
                distance = np.linalg.norm(paths[:, None] - pack, axis=2)
                bias += .17 * np.maximum(0., 1.-distance/550).sum(axis=1)
                if previous:
                    bias -= .45 * (DIRECTIONS @ DIRECTIONS[int(previous)])
        dx, dy = (DIRECTIONS*205).T
        wx = np.maximum(0., 1-np.minimum(px+dx, w-px-dx)/210.)
        wy = np.maximum(0., 1-np.minimum(py+dy, h-py-dy)/210.)
        edge = 3.6 if self.recovering else 1.9
        return bias + edge*(wx**2 + wy**2) + 2.6*wx*wy


def bull_contact(state, risks):
    """Bull has no weapons. Trigger an explosion on a common enemy while healthy."""
    player, combat = state["player"], state.get("combat") or {}
    if combat.get("character_id") != "character_bull" or combat.get("weapons"):
        return None
    hp, capacity = player.get("health") or 0, player.get("max_health") or 0
    wave = state.get("wave", {}).get("number", 1)
    if capacity <= 0 or hp < max(13, capacity * (.72 if wave < 12 else .83)) or wave >= 20:
        return None
    return _approach_enemy(state, risks, explosion=True)


def masochist_contact(state, risks):
    """Trade a recoverable hit for a stack, with room to heal between trades."""
    combat = state.get("combat") or {}
    if combat.get("character_id") != "character_masochist":
        return None
    player = state["player"]
    hp, cap = player.get("health") or 0., player.get("max_health") or 0.
    wave = state.get("wave") or {}
    stats = combat.get("hud_stats") or {}
    damage = stats.get("percent_damage")
    scissors = any("scissors" in w.get("id", "") or "circular_saw" in w.get("id", "")
                   for w in combat.get("weapons", ()))
    number = wave.get("number", 0)
    if (not isinstance(damage, (float, int)) or damage >= (5 if scissors else -35)
            or not 1 <= number <= (16 if scissors else 8) or (wave.get("time_left") or 0.) < 5
            or cap < 18 or hp < .85 * cap or state.get("attack_indicators")):
        return None
    if number > 8:
        # Budget a high roll on the next ordinary hit and two more on
        # exit. A charging enemy can invalidate that estimate immediately.
        armor = stats.get("armor", 0)
        incoming = max(number+4, max((e.get("contact_damage") or 0
                                      for e in state.get("enemies", ())), default=0))
        hit = incoming * (1 - armor/(15 + abs(armor)))
        if (hp < 3.5 * hit or stats.get("hp_regeneration", 0) < 12
                or any(e.get("is_elite") or e.get("is_boss") or e.get("boss_roster")
                       for e in state.get("enemies", ()))):
            return None
    return _approach_enemy(state, risks, explosion=False)


def lich_guard(state, risks):
    """Allow an isolated light hit inside an active Sharp Tooth swing.

    Lich's heal triggers only need a small amount of missing health. Stop
    seeking contact as soon as HP falls or passive damage supplies a trigger.
    """
    combat = state.get("combat") or {}
    if combat.get("character_id") != "character_lich":
        return False
    player, wave = state["player"], state.get("wave") or {}
    hp, cap = player.get("health"), player.get("max_health")
    stats, items = combat.get("hud_stats") or {}, combat.get("tactic_items") or {}
    if (not cap or hp != cap or hp < 35 or not 4 <= wave.get("number", 0) <= 15
            or (wave.get("time_left") or 0) <= 7 or state.get("attack_indicators")
            or risks[0].indicator > 0 or risks[0].projectile_total > 0 or risks[0].boundary_total > .02
            or stats.get("hp_regeneration", 0) < 10 or stats.get("lifesteal", 0) < 10
            or any(items.get("item_"+i) for i in ("blood_donation", "bloody_hand", "blood_bag"))):
        return False
    teeth = [w for w in combat.get("weapons", ()) if "sharp_tooth" in w.get("id", "")]
    if len(teeth) < 4 or sum(ready_by(w, .13) for w in teeth) < 2:
        return False
    pos = np.array(vec(player["position"]))
    armor = stats.get("armor", 0)
    target = False
    for e in state.get("enemies", ()):
        if not e.get("position") or e.get("dead"):
            continue
        if any(e.get(k) for k in ("is_boss", "is_elite", "boss_roster")):
            return False
        gap = np.asarray(vec(e["position"]))-pos
        velocity = np.asarray(vec(e.get("velocity")))
        if min(np.linalg.norm(gap), np.linalg.norm(gap+.28*velocity)) > 245:
            continue
        hit = (e.get("contact_damage") or 0) * (1 - armor / (15 + abs(armor)))
        if (target or e.get("id") not in ("baby_alien", "chaser") or e.get("is_charging")
                or e.get("is_attacking") or hypot(*velocity) > 390
                or not 0 < hit <= min(hp*.11, 7.)
                or hypot(*gap) > .82*(combat.get("weapon_range") or 135.)):
            return False
        target = True
    return target


def _approach_enemy(state, risks, *, explosion):
    player, combat = state["player"], state["combat"]
    pos = np.asarray(vec(player["position"]))
    medical = not explosion and any("scissors" in w.get("id", "") or "circular_saw" in w.get("id", "")
                                    for w in combat.get("weapons", ()))
    stats = combat.get("hud_stats") or {}
    # A wave of helmet aliens left Scissors on -95% for 35 seconds.
    # Allow one light contact only if its observed damage fits both the
    # health buffer and a short recovery. Count armor, never assume dodge.
    cap = min(.18 * (player.get("health") or 0), .21 * max(0, stats.get("hp_regeneration", 0)))
    armor = stats.get("armor", 0)
    targets, hazards = [], []
    for e in state.get("enemies", ()):
        if not e.get("position") or e.get("dead"):
            continue
        dist = np.asarray(vec(e["position"])) - pos
        if any(e.get(k) for k in ("is_boss", "is_elite", "boss_roster", "is_attacking")):
            if hypot(*dist) < 350:
                return None
            continue
        light = e.get("id") in ("baby_alien", "chaser")
        if medical and e.get("id") == "helmet_alien":
            incoming = e.get("contact_damage") or 0
            light = 0 < incoming * (1 - armor / (15 + abs(armor))) <= cap
        fast = e.get("is_charging") or hypot(*vec(e.get("velocity"))) > 480
        if not explosion and (not light or fast):
            if hypot(*dist) < 420:
                if not medical or fast or hypot(*dist) < 215:
                    return None
                hazards.append(dist + .24*np.asarray(vec(e.get("velocity"))))
            continue
        if e.get("id") in ("baby_alien", "chaser", "helmet_alien", "fin_alien", "pursuer"):
            targets.append(dist + .10*np.asarray(vec(e.get("velocity"))))
    if not targets:
        return None
    if medical:
        # Let a weak contact arrive in the arc of an imminent swing.
        # Do not oscillate through the enemy while the hit is resolving.
        room = [hypot(*d) for d in targets]
        reach = combat.get("weapon_range") or 150
        if (not hazards and min(room) < .72*reach and sum(d < reach for d in room) <= 2
                and any(w.get("ready") for w in combat["weapons"])
                and risks[0].projectile_total <= 0 and risks[0].boundary_total <= .05
                and risks[0].indicator <= 0):
            return 0
    paths = .24 * float(combat.get("move_speed") or 300) * DIRECTIONS
    dist = np.linalg.norm(paths[:, None] - np.asarray(targets), axis=2)
    # Prefer a pack in blast radius. Keep the normal telegraph, projectile
    # and wall checks, and return control to evasion when health drops.
    score = dist.min(axis=1)
    if explosion:
        score -= 18 * np.clip(1 - dist / 180, 0., 1.).sum(axis=1)
    elif medical:
        # Approach a weak target on the clear side of a mixed pack. Reject
        # a path that would bring the strong unit closer or trap us in a knot.
        if hazards:
            other = np.linalg.norm(paths[:, None]-np.asarray(hazards), axis=2)
            score[(other < np.maximum(205., other[0]-5)).any(axis=1)] = np.inf
            score[0] = np.inf
        score[(dist < 96.).sum(axis=1) > 3] = np.inf
    for i in range(len(score)):
        risk = risks[i]
        if (risk.indicator > 0 or risk.projectile + risk.projectile_path > .15
                or not explosion and (risk.projectile_total > 0 or risk.boundary_total > .05)):
            score[i] = np.inf
        else:
            score[i] += 105 * (risk.boundary + risk.boundary_path)
    if medical and hazards:
        score[dist.min(axis=1) >= dist[0].min()] = np.inf
    action = int(score.argmin())
    return action if np.isfinite(score[action]) else None


def approach_loot(state, risks, costs):
    """Close a safe gap to a fleeing looter or an isolated tree."""
    enemies = state.get("enemies") or ()
    wave = state.get("wave") or {}
    if (len(enemies) > 28 or state.get("attack_indicators") or wave.get("number") == 20
            or (wave.get("time_left") or 0.) < 4 or indirect_attacks(state)):
        return None
    combat, player = state.get("combat") or {}, state["player"]
    reach = combat.get("weapon_range") or 0
    if (reach < 95 or player.get("health", 0) < .67*(player.get("max_health") or 1)
            or any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies)):
        return None
    loot = [e for e in enemies if (e.get("is_loot") or e.get("id") in ("looter", "looting_pig"))
            and e.get("position") and not e.get("dead")]
    trees = state.get("trees") or ()
    if not loot and (not trees or len(enemies) > 12 or combat.get("character_id") in (
            "character_explorer", "character_cryptid")):
        return None
    center = np.asarray(vec(player["position"]))
    if loot:
        target = min(loot, key=lambda e: hypot(*(vec(e["position"]) - center)))
        offset = vec(target["position"]) - center + .16*np.asarray(vec(target.get("velocity")))
        if not max(107, .58*reach) < np.linalg.norm(offset) < 900:
            return None
        return clear_approach(offset, combat, risks, costs, 90.)
    offset = min((vec(t) - center for t in trees), key=lambda d: d @ d)
    if not max(62., .79*reach) < np.linalg.norm(offset) <= max(455., reach + 185.):
        return None
    return clear_approach(offset, combat, risks, costs, 35.)


def approach_egg(state, risks, costs):
    """Get stationary eggs within auto-attack range while a lane is clear."""
    enemies = state.get("enemies") or ()
    if len(enemies) > 18 or state.get("attack_indicators") or indirect_attacks(state):
        return None
    eggs = [e for e in enemies if e.get("id") in ("slasher_egg", "infected_slasher_egg")
            and not e.get("dead") and e.get("position")]
    if not eggs or any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies):
        return None
    player = state["player"]
    combat = state.get("combat") or {}
    reach = combat.get("weapon_range") or 0
    if reach < 105 or player.get("health", 0) < .62*player.get("max_health", 1):
        return None
    center = np.asarray(vec(player["position"]))
    offset = min((vec(e["position"])-center for e in eggs), key=lambda d: d @ d)
    distance = np.linalg.norm(offset)
    if distance <= .82*reach or distance > 840:
        return None
    return clear_approach(offset, combat, risks, costs, 90.)


def approach_fruit(state, risks, costs, *, routes=None, blocked=(), previous=None, interval_ms=0.):
    """Seek healing and full-health pickups that have a measured benefit."""
    player, combat = state["player"], state.get("combat") or {}
    character = combat.get("character_id")
    hp, cap = player.get("health") or 0, player.get("max_health") or 0
    if (not cap or character in ("character_golem", "character_wounded", "character_vampire")
            or state.get("attack_indicators")):
        return None
    items = combat.get("tactic_items") or {}
    chunky = character == "character_chunky"
    extra = character in ("character_farmer", "character_glutton") or bool(
        items.get("item_extra_stomach") and character in ("character_chunky", "character_pacifist"))
    if items.get("item_torture") and not extra and not items.get("item_spicy_sauce"):
        # Fixed healing disables the fruit's HP benefit. Preserve other
        # uses such as a detonation or full-health character mechanic.
        return None
    heal_at = {"character_lich": 1., "character_chunky": 1.}.get(character, .72)
    if not extra and hp >= heal_at * cap:
        return None
    enemies = state.get("enemies") or ()
    glutton = character == "character_glutton"
    wave = state.get("wave") or {}
    pressure = (wave.get("number") == 20 or len(enemies) > (32 if glutton or chunky else 18)
                or any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies))
    # During a boss or a dense wave, accept only a short healing detour.
    # Keep the fruit for a larger loss when less than six HP is missing.
    if pressure and (not chunky or routes is None or cap - hp < min(6, .15*cap)):
        return None
    fruit = [f for f in state.get("pickups", ()) if f.get("position") and
             (f.get("category") == "healing" or f.get("id") == "consumable_fruit")
             and "poison" not in str(f.get("id", "")) and (f.get("healing") or 0) >= 0]
    if not fruit:
        return None
    center = np.asarray(vec(player["position"]))
    if chunky or (glutton and enemies):
        max_distance = 580. if chunky else 465.
        if pressure:
            lag, vx, vy = input_lead(state, previous, interval_ms)
            center = center + lag*np.array([vx, vy])
            horizon = min(ROUTE_HORIZON, max(0., (wave.get("time_left") or 0.) - lag))
            max_distance = horizon * (combat.get("move_speed") or 300.)
        # Favor fruit with enemies near its predicted pickup point. A
        # blocked fruit must not prevent choosing another clear approach.
        options = []
        pack = [e for e in enemies if e.get("position") and not e.get("dead")]
        points = np.array([vec(f["position"]) for f in fruit])
        for i, f in enumerate(fruit):
            target = np.asarray(vec(f["position"]))
            offset = target - center
            distance = np.linalg.norm(offset)
            if distance > max_distance:
                continue
            action = clear_approach(offset, combat, risks, costs, 0.)
            if action is None or action in blocked:
                continue
            # The approach itself and an alternative moving exit must
            # both be clear. Recheck this after each observation.
            if pressure and (routes[action, action] >= .18 or not any(
                    k != action and k not in blocked and routes[action, k] < .34
                    for k in range(1, 9))):
                continue
            eta = min(.38, distance / max(150., combat.get("move_speed") or 300))
            hits = 0.
            if glutton or items.get("item_spicy_sauce"):
                hits = sum(max(0., 1.-hypot(*(target - vec(e["position"]) -
                           eta*np.asarray(vec(e.get("velocity")))))/180.) for e in pack)
            chain = 0.
            if chunky and len(points) > 1:
                # Two-leg route to fruit. A short, clear follow-up counts
                # only as a preference. Recheck hazards on the next turn.
                gaps = np.linalg.norm(points-points[i], axis=1)
                gaps[i] = np.inf
                chain = max(0., 1.-gaps.min()/260.)
            options.append((min(4., hits) + chain - distance/180., action))
        return max(options)[1] if options else None
    offset = min((vec(f["position"])-center for f in fruit), key=lambda d: d @ d)
    if np.linalg.norm(offset) > (465 if extra else 350):
        return None
    return clear_approach(offset, combat, risks, costs, 0.)


def clear_approach(offset, combat, risks, costs, stop):
    distance = np.linalg.norm(offset)
    if distance < 12:
        return None
    step = min(distance, .18*(combat.get("move_speed") or 300))
    gaps = np.linalg.norm(offset - step*DIRECTIONS, axis=1)
    for a in np.argsort(gaps):
        if gaps[a] > distance - .45*step:
            break
        r = risks[int(a)]
        if (gaps[a] >= stop and (costs is None or costs[a] < .18) and r.indicator <= 0
                and r.projectile_total < .02 and r.boundary_total < .05
                and r.enemy + r.enemy_path < .05 and r.total < .36):
            return int(a)
    return None


def avoid_contact(state, risks, selected, previous=None, orbit=None, *, collecting=False,
                  interval_ms=0., blocked=(), pickup=None):
    if orbit is not None:
        orbit.tactic = ""
        orbit.stop_exit = 0
        orbit.routes_scored = False
        orbit.policy_costs = None
        orbit.trade_directions.clear()
        orbit.input_delay_s = orbit.clock.forecast(state, previous)
        if orbit.input_delay_s is not None:
            # All 81 paths and any later alternate routes share one forecast.
            # Never add internal fields to the observation used for learning.
            state = dict(state, _input_delay_s=orbit.input_delay_s)
    if not state.get("player", {}).get("position"):
        return selected
    motion = orbit.motion.measure(state) if orbit is not None else None
    combat = state.get("combat") or {}
    character = combat.get("character_id")
    if character in SPECIAL:
        if 0 not in blocked and lich_guard(state, risks):
            if orbit is not None:
                orbit.tactic = "lich_guard"
            return 0
        if any(e.get("contact_damage") for e in state.get("enemies", ())):
            contact = paid_contact(state, risks, blocked, motion, previous, interval_ms,
                                   choices=orbit.trade_directions if orbit is not None else None)
            if contact is not None:
                if orbit is not None:
                    orbit.tactic = contact[1]
                return contact[0]
        else:
            # Older observations lack individual enemy damage estimates.
            attack = bull_contact(state, risks) if character == "character_bull" else masochist_contact(state, risks)
            if attack is not None and attack not in blocked:
                if orbit is not None:
                    orbit.tactic = ("explode" if character == "character_bull"
                                    else "brace" if attack == 0 else "retaliate")
                return attack
    clearance = np.full(len(FIRST), np.inf) if pillar_charge(state) else None
    routes = route_matrix(state, motion, previous, interval_ms=interval_ms, clearance=clearance)
    if clearance is not None:
        step = pillar_turn(state, routes, clearance, selected, previous, blocked, interval_ms)
        if step is not None:
            if orbit is not None:
                orbit.tactic = "pillar_turn"
            return step
    costs = continuation_costs(routes)
    if orbit is not None:
        orbit.routes_scored = True
        orbit.policy_costs = costs
    turn = sidestep(state, risks, selected, routes, costs, blocked, motion,
                    *input_lead(state, previous, interval_ms), previous)
    if turn is not None:
        if orbit is not None:
            orbit.tactic = turn[1]
        return turn[0]
    if (character == "character_technomage" and pickup is not None
            and covered_pickup(state, pickup, selected, risks, costs, blocked,
                               input_lead(state, previous, interval_ms))):
        if orbit is not None:
            orbit.tactic = "covered_pickup"
        return selected
    towards = structure_route(state, risks, costs)
    if towards is not None:
        if orbit is not None:
            orbit.tactic = "cluster"
        return towards
    rhino = rhino_threat(state)
    if rhino:
        step = rhino_turn(state, rhino, risks, costs, routes, blocked, selected, previous, interval_ms)
        if step is not None:
            if orbit is not None:
                orbit.tactic = "rhino_step"
            return step
    elif character == "character_streamer":
        crossing = tower_cross(state, risks, costs, previous, interval_ms, blocked)
        if crossing is not None:
            if orbit is not None:
                orbit.tactic = "tower_cross"
            return crossing
    if 0 not in blocked and safe_stop(state, risks, routes, interval_ms=interval_ms):
        if orbit is not None:
            orbit.tactic = "burst" if state["combat"]["character_id"] == "character_soldier" else "bank"
        return 0
    if character == "character_soldier" and 0 not in blocked and previous != 0:
        if orbit is not None and state.get("stop_steps"):
            release = timed_volley(state, risks, previous, blocked, interval_ms)
            if release is not None:
                orbit.stop_exit = release
                orbit.tactic = "timed_volley"
                return 0
        if (state.get("attack_indicators") and risks[0].indicator <= 0
                and any(w.get("ready") for w in combat.get("weapons", ()))):
            pulse = route_matrix(state, motion, previous, interval_ms=interval_ms, pulse=True)
            shot = warning_shot(state, risks, None if pulse is None else pulse[0], blocked,
                                *input_lead(state, previous, interval_ms))
            if shot:
                if orbit is not None:
                    orbit.tactic = shot
                return 0
        target = volley_target(state, risks, costs, *input_lead(state, previous, interval_ms))
        if target is not None:
            # Only the nearest body can be removed in this forecast. Keep
            # all shots and check for two distinct moving exits after firing.
            rest = dict(state, enemies=[e for e in state["enemies"] if e is not target])
            after = route_matrix(rest, motion, previous, interval_ms=interval_ms, pulse=True)
            if after is None or (after[0, 1:].min() < 1.8 and (after[0, 1:] < 5.).sum() >= 2):
                if orbit is not None:
                    orbit.tactic = "stop_volley"
                return 0
    if orbit is not None:
        escape = orbit.wall_exit(state, risks, costs)
        if escape is not None:
            return escape
    if state.get("pickups"):
        if character == "character_hunter":
            edge = edge_material(state, risks, routes, blocked, *input_lead(state, previous, interval_ms))
            if edge is not None:
                if orbit is not None:
                    orbit.tactic = "edge_material"
                return edge
        fruit = approach_fruit(state, risks, costs, routes=routes, blocked=blocked,
                               previous=previous, interval_ms=interval_ms)
        if fruit is not None and fruit not in blocked:
            if orbit is not None:
                orbit.tactic = "fruit"
            return fruit
    position = hold_ground(state, risks, routes, costs)
    if position is not None:
        if orbit is not None:
            orbit.tactic = position[1]
        return position[0]
    if character == "character_streamer":
        lane = tower_lane(state, risks, routes, costs, previous, interval_ms, blocked)
        if lane is not None:
            if orbit is not None:
                orbit.tactic = "tower_lane"
            return lane
    if state.get("wave", {}).get("number") == 7:
        egg = approach_egg(state, risks, costs)
        if egg is not None:
            return egg
    loot = approach_loot(state, risks, costs)
    if loot is not None:
        return loot
    bias = orbit.bias(state, previous) if orbit is not None else None
    recovering = bool(orbit and orbit.recovering)
    if bias is None and melee_loadout(state):
        bias = axe_sweep(state, selected)
    closing = None if recovering else closing_pass(state, costs, risks)
    if closing is not None:
        bias = closing if bias is None else bias + closing
    if (state.get("combat") or {}).get("character_id") == "character_speedy":
        # Standing still costs Speedy 100 armor. Prefer a tangential step
        # whenever there is one without an imminent impact.
        motion = np.zeros(9)
        motion[0] = 5.
        bias = motion if bias is None else bias + motion
    if costs is None:
        costs = np.zeros(9)

    def refine(choice):
        if orbit is None:
            return choice
        if choice in blocked and collecting and selected not in blocked and costs[selected] < .22:
            choice = selected
        if recovering:
            orbit.tactic = "recover"
            return choice
        lag = input_lead(state, previous, interval_ms)[0]
        decision = tactical_move(state, risks, choice, costs, routes, previous,
                                 lag=lag, collecting=collecting)
        if decision is not None and decision[0] not in blocked:
            orbit.tactic = decision[1]
            return decision[0]
        income = material_run(state, risks, choice, costs, routes, previous, lag, blocked)
        if income is not None:
            orbit.tactic = income[1]
            return income[0]
        return choice

    if bias is None and costs[selected] < .39:
        return refine(selected)
    # Preserve the existing timed-attack, charge, and long-range forecasts.
    # A possible future wall penalty must not outweigh an imminent impact.
    warning = np.array([risks[k].indicator for k in range(9)])
    if orbit is not None and orbit.active:
        step = short_sidestep(state, routes, costs, warning, selected, previous,
                              interval_ms=interval_ms)
        if step is not None:
            return step
    other = np.array([risks[k].total - warning[k] for k in range(9)])
    cost = costs + 1.8*warning + .19*np.minimum(7., other)
    if bias is not None:
        cost += bias
        if not recovering and melee_loadout(state):
            cost -= pack_pass(state, costs, warning, risks)
    if previous is not None:
        cost += .14 * (1. - DIRECTIONS @ DIRECTIONS[int(previous)])
    cost[0] += .35
    cost[selected] -= .33 if bias is None else .16
    if (collecting and bias is not None and costs[selected] < .22 and warning[selected] <= 0
            and risks[selected].projectile_total < .05 and risks[selected].boundary_total < .05):
        # A safe pickup one turn off the orbit should survive the orbit's
        # heading preference. Do not give up an escape to get to a drop.
        cost[selected] -= .55
    cost[warning > warning[selected] + .05] = np.inf
    choice = int(cost.argmin())
    if bias is None and costs[choice] + .16 >= costs[selected]:
        return refine(selected)
    if recovering:
        return refine(choice)
    if bias is not None and melee_loadout(state) and orbit is not None and orbit.active:
        choice = axe_boss_pass(state, choice, costs, warning, cost)
    elif bias is not None and not melee_loadout(state):
        choice = maintain_range(state, choice, costs, warning)
    return refine(choice)
