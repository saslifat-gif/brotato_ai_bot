"""Short-horizon contact avoidance for the Danger 5 runner.

Each possible first input gets a second turn. Compute swept distances on
every segment, allowing ordinary pursuers to turn too. Committed dashes
and bullets continue on their reported velocity. Only the first input is
used, then we solve again with the next live observation.
"""
from __future__ import annotations

from math import hypot

import numpy as np

from brotato_ai.control.enemy_profiles import vec
from brotato_ai.domain.actions import ACTION_VECTORS


DIRECTIONS = np.array(list(ACTION_VECTORS.values()), dtype=float)
FIRST = np.repeat(DIRECTIONS, 9, axis=0)
SECOND = np.tile(DIRECTIONS, (9, 1))
TURN = 1. - (FIRST * SECOND).sum(axis=1)
CONTAINERS = frozenset(("playerprojectiles", "enemyprojectiles", "projectiles"))


class BulletMotion:
    """Recover motion when rotating enemy shots report zero velocity.

    Use two control intervals to reduce physics-tick jitter. Do not reuse a
    track after a gap, a wave transition or a long interval between frames.
    """
    def __init__(self):
        self.context = None
        self.last = {}
        self.prior = {}

    def measure(self, state):
        now = state.get("published_at_ms")
        key = state.get("session"), state.get("wave", {}).get("number")
        if key != self.context or now is None:
            self.context, self.last, self.prior = key, {}, {}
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
            boss = any(obj.get(k) for k in ("is_boss", "is_elite", "boss_roster"))
            reach = radius + max(8., float(obj.get("radius") or (16 if bullet else 25)))
            if distance > reach + .57*(speed + v) + (180 if boss else 85):
                continue
            follows = ("follow_target" in obj.get("movement_type", "") or
                       obj.get("id") in ("charger", "bruiser", "chaser", "baby_alien",
                                         "helmet_alien", "pursuer", "fin_alien"))
            # Boosted pursuers and fins can exceed the usual dash threshold
            # while still steering. A charging enemy commits to its line.
            tracking_limit = 780 if obj.get("id") in ("pursuer", "fin_alien") else 575
            # The bridge's is_charging tag also names the enemy's *type*.
            # At walking speed a charger can still turn before attacking.
            committed = obj.get("is_charging") and obj.get("is_attacking")
            tracking = (not bullet and not boss and follows and not committed
                        and 15 < v < tracking_limit
                        and (px-x)*vx + (py-y)*vy > .45*distance*v)
            fragile = (not bullet and not boss and obj.get("id") == "baby_alien"
                       and 0 < (obj.get("health") or 0) <= 40)
            yield x-px, y-py, vx, vy, reach, v, tracking, boss, bullet, fragile


def input_lead(state, previous=None):
    """Estimate travel until the new command takes effect at 24 Hz.

    During a turn the reported velocity often still reflects the command
    from two observations ago. Positions on the next frame reflect roughly
    60% of an interval on the previous input, then the new direction.
    """
    if previous is not None:
        speed = max(150., float(state.get("combat", {}).get("move_speed") or 300))
        vx, vy = speed * DIRECTIONS[int(previous)]
        return .026, vx, vy
    return .016, *vec(state["player"].get("velocity"))


def route_matrix(state, measured=None, previous=None):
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
    weights = 1 + .65 * boss + .23 * bullet
    total = np.zeros(len(FIRST))
    ax = np.zeros(len(FIRST))
    ay = np.zeros(len(FIRST))
    # Respect the walls even during the short command delay.
    lag, ux, uy = input_lead(state, previous)
    wall_x = min(width-12, max(12., px + lag*ux))
    wall_y = min(height-12, max(12., py + lag*uy))
    x = x + lag*vx - (wall_x-px)
    y = y + lag*vy - (wall_y-py)
    for i, (dt, discount) in enumerate(((.08, 1.), (.09, .85), (.10, .56), (.12, .37), (.15, .21))):
        if i > 0 and follow.any():
            scale = v / np.maximum(1., np.sqrt(x*x+y*y))
            vx = np.where(follow, -x*scale, vx)
            vy = np.where(follow, -y*scale, vy)
        direction = FIRST if i < 2 else SECOND
        tx = np.clip(ax + speed*dt*direction[:, 0], radius-wall_x, width-radius-wall_x)
        ty = np.clip(ay + speed*dt*direction[:, 1], radius-wall_y, height-radius-wall_y)
        dx, dy = dt*vx - (tx-ax)[:, None], dt*vy - (ty-ay)[:, None]
        fraction = np.clip(-(x*dx+y*dy) / np.maximum(1e-6, dx*dx+dy*dy), 0., 1.)
        mx, my = x + dx*fraction, y + dy*fraction
        gap = np.sqrt(mx*mx + my*my) - reach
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


def short_sidestep(state, routes, costs, warning, selected, previous=None):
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
    lag, ux, uy = input_lead(state, previous)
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


def melee_loadout(state):
    """Use swing reach for melee-only fighters, excluding defensive tools."""
    combat = state.get("combat") or {}
    if not combat.get("melee_count") or combat.get("ranged_count"):
        return False
    character = combat.get("character_id")
    if character == "character_demon":
        return True
    from brotato_ai.ui.roster import PROFILES
    return character in PROFILES and character not in {
        "character_engineer", "character_streamer", "character_pacifist"}


def safe_stop(state, risks, routes):
    """Let a Soldier fire, or a Streamer earn materials, in a clear lane."""
    combat = state.get("combat", {})
    character = combat.get("character_id")
    if character not in {"character_soldier", "character_streamer"}:
        return False
    if risks[0].indicator > 0 or state.get("attack_indicators"):
        return False
    if character == "character_soldier":
        p = vec(state["player"]["position"])
        reach = combat.get("weapon_range") or 350
        if not any(e.get("position") and not e.get("dead")
                   and hypot(*(np.subtract(vec(e["position"]), p))) <= reach
                   for e in state.get("enemies", ())):
            return False
        # Leave time to dodge after a short burst.
        return routes is None or routes[0].min() < .34
    if state.get("wave", {}).get("time_left", 0) < 9 or len(state.get("enemies", [])) >= 12:
        return False
    return routes is None or routes[0, 0] < .18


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
    reach = max(140., combat.get("weapon_range") or 200)
    ideal = min(195., max(139., .64*reach))
    paths = origin + DIRECTIONS * (combat.get("move_speed") or 300) * dt
    distance = np.linalg.norm(paths - (vec(target["position"]) + dt*velocity), axis=1)
    if distance[selected] <= ideal + 12:
        return selected
    arena = state.get("arena", {})
    bounds = np.array([arena.get("width") or 2048, arena.get("height") or 1536])
    wall = np.minimum(paths, bounds - paths).min(axis=1)
    safe = (contact <= min(.91, contact[selected] + .17)) & (warning <= 0)
    safe &= (wall >= 128) & (distance >= max(128., ideal - 28))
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
    """Aim the movement tangent at the nearest boss, maintaining SMG range."""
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
    reach = state.get("combat", {}).get("weapon_range") or 400
    ideal = min(375., max(250., .70*reach))
    if melee_loadout(state):
        ideal = min(255., max(149., .83*reach))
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
    if (len(enemies) >= 40 or contact[selected] >= 1.5 or warning[selected] > 0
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
    radius = combat.get("weapon_range") or 400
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


class Orbit:
    """Maintain a direction around the arena while a large pack gives chase.

    Stopping as soon as all threats are outside contact range lets a horde
    close the remaining exits. Steer toward an ellipse inside the arena and
    commit to a turn until several consecutive decisions force a reversal.
    """
    def __init__(self):
        self.context = None
        self.motion = BulletMotion()
        self.side = 1
        self.reverse = 0
        self.active = False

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
        threshold = 7 if wave.get("is_horde") else 19
        if n < threshold - (5 if self.active else 0) and not bosses:
            self.active = False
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
        if n >= 30:
            speed = state.get("combat", {}).get("move_speed") or 300
            bias += corner_pressure(px, py, w, h, speed)
        if n >= 40:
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
        return bias + 1.9*(wx**2 + wy**2) + 2.6*wx*wy


def avoid_contact(state, risks, selected, previous=None, orbit=None):
    if not state.get("player", {}).get("position"):
        return selected
    routes = route_matrix(state, orbit.motion.measure(state) if orbit is not None else None, previous)
    if safe_stop(state, risks, routes):
        return 0
    costs = continuation_costs(routes)
    bias = orbit.bias(state, previous) if orbit is not None else None
    if bias is None and melee_loadout(state):
        bias = axe_sweep(state, selected)
    if bias is None and (costs is None or costs[selected] < .39):
        return selected
    if costs is None:
        costs = np.zeros(9)
    # Preserve the existing timed-attack, charge, and long-range forecasts.
    # A possible future wall penalty must not outweigh an imminent impact.
    warning = np.array([risks[k].indicator for k in range(9)])
    if orbit is not None and orbit.active:
        step = short_sidestep(state, routes, costs, warning, selected, previous)
        if step is not None:
            return step
    other = np.array([risks[k].total - warning[k] for k in range(9)])
    cost = costs + 1.8*warning + .19*np.minimum(7., other)
    if bias is not None:
        cost += bias
    if previous is not None:
        cost += .14 * (1. - DIRECTIONS @ DIRECTIONS[int(previous)])
    cost[0] += .35
    cost[selected] -= .33 if bias is None else .16
    cost[warning > warning[selected] + .05] = np.inf
    choice = int(cost.argmin())
    if bias is None and costs[choice] + .16 >= costs[selected]:
        return selected
    if bias is not None and melee_loadout(state) and orbit is not None and orbit.active:
        choice = axe_boss_pass(state, choice, costs, warning, cost)
    elif bias is not None and not melee_loadout(state):
        choice = maintain_range(state, choice, costs, warning)
    return choice
