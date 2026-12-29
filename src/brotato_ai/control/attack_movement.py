"""Manual input changes for direct attackers. Never rely on random dodge."""
from __future__ import annotations

from math import hypot

import numpy as np

from brotato_ai.control.battle_tactics import DIR, attack_reach, ready_by
from brotato_ai.control.circle_risk import circle_risk
from brotato_ai.control.enemy_profiles import committed_dash, vec
from brotato_ai.control.slash_risk import slash_risk
from brotato_ai.control.stop_window import tap_clearances
from brotato_ai.domain.offense import ATTACK_BUILDS


def edge_material(state, risks, routes, blocked, lag, vx, vy):
    """Reach a side drop in a quiet Hunter closing, with two inward exits.

    A long straight projection can hit the boundary well after the actual
    turn. Check the short input and return separately. Never discount a
    collision or pursue a drop into the corner.
    """
    combat = state.get("combat") or {}
    wave, player = state.get("wave") or {}, state["player"]
    left = wave.get("time_left") or 0
    if (combat.get("character_id") != "character_hunter" or not 1 <= wave.get("number", 0) <= 9
            or not .25 < left <= 6 or not player.get("max_health")
            or player.get("health") != player["max_health"] or state.get("attack_indicators")
            or lag > .06 or not state.get("pickups")
            or any(p.get("hostile", True) and not p.get("dead") for p in state.get("projectiles", ()))):
        return None
    speed = combat.get("move_speed") or 450.
    p = np.array(vec(player["position"]))
    coast = p + lag*np.array((vx, vy))
    arena = state.get("arena") or {}
    extent = np.array([arena.get("width") or 2048., arena.get("height") or 1536.])
    wall = np.minimum(coast, extent-coast)
    side = wall.argmin()
    if wall[side] > 345 or wall[1-side] < 260:
        return None
    for e in state.get("enemies", ()):
        if e.get("dead"):
            continue
        if (not e.get("position") or e.get("is_elite") or e.get("is_boss")
                or e.get("boss_roster") or e.get("is_charging")):
            return None
        gap = hypot(*(vec(e["position"])-p))
        if gap < max(485., (speed + hypot(*vec(e.get("velocity"))))*(.36 + lag) + 110.):
            return None
    drops = [d for d in state["pickups"] if d.get("category") == "material" and d.get("position")]
    if not drops:
        return None
    pos = np.array([vec(d["position"]) for d in drops])
    delta = pos - coast
    usable = ((np.minimum(pos, extent-pos)[:, side] < 125)
              & (np.minimum(pos, extent-pos)[:, 1-side] >= 245)
              & (np.linalg.norm(delta, axis=1) > 60))
    if not usable.any():
        return None
    # Limit travel to a conservative 72 units from the nearest wall.
    inward = DIR[:, side] * (1 if coast[side] < extent[side]/2 else -1)
    exits = [k for k in range(1, 9) if k not in blocked and inward[k] > .5
             and risks[k].indicator <= 0 and risks[k].projectile_total <= .01
             and risks[k].enemy_total < .05]
    if len(exits) < 2:
        return None
    weights = np.sqrt([min(10., max(1., d.get("material_value") or 1)) for d in drops])
    best, choice = .25, None
    for a in range(1, 9):
        r = risks[a]
        if (a in blocked or inward[a] >= 0 or r.boundary_total < .05 or r.indicator > 0
                or r.projectile_total > .01 or r.enemy_total >= .05
                or routes is not None and (routes[a, exits] < .48).sum() < 2):
            continue
        room = (wall[side]-72.) / -inward[a]
        length = min(speed*min(.48, left-lag), room)
        if length < .10*speed:
            continue
        along = np.clip(delta @ DIR[a], 0., length)
        gap = np.linalg.norm(delta - along[:, None]*DIR[a], axis=1)
        value = (weights * usable * (along >= 35) * np.clip(1-gap/95., 0., 1.)).sum()
        if value > best:
            best, choice = value, a
    return choice


def timed_volley(state, risks, previous, blocked, interval_ms):
    """Choose a preplanned escape after a 2-step stop for loaded shotguns.

    For the next nine steps, allow each nearby body to move arbitrarily
    within a speed budget. Keep two exits, without needing a kill or dodge.
    """
    combat = state.get("combat") or {}
    if (state.get("stop_steps") != 2 or state.get("physics_hz") != 60
            or state.get("time_scale") != 1 or not previous or 0 in blocked
            or combat.get("character_id") != "character_soldier"
            or state.get("_input_delay_s", 1.) > .04 or not 0 < interval_ms <= 80
            or state.get("attack_indicators") or risks[0].indicator > 0
            or risks[0].projectile_total > .01
            or any(p.get("hostile", True) and not p.get("dead") for p in state.get("projectiles", ()))):
        return None
    guns = [w for w in combat.get("weapons", ()) if w.get("ready")
            and not w.get("is_reloading") and (w.get("range") or 0) > 0
            and w.get("id", "").startswith("weapon_double_barrel_shotgun")]
    if len(guns) < 2:
        return None
    player, arena = state["player"], state.get("arena") or {}
    speed = combat.get("move_speed") or 0.
    if (not 150 <= speed <= 1000 or player.get("radius") != 21
            or not arena.get("width") or not arena.get("height")):
        return None
    origin = px, py = vec(player["position"])
    reach = min(310., sorted(w["range"] for w in guns)[-2] - 20.)
    centers, rates, radii = [], [], []
    target = False
    for e in state.get("enemies", ()):
        if e.get("dead"):
            continue
        if (e.get("is_boss") or e.get("is_elite") or e.get("boss_roster")
                or not e.get("position") or not e.get("radius") or not e.get("velocity")):
            return None
        x, y = vec(e["position"])
        d = hypot(x-px, y-py)
        target |= d <= reach
        radius = 21. + e["radius"]
        rate = hypot(*vec(e["velocity"]))
        if e.get("is_charging"):
            rate = max(900., rate)
        elif rate < 20:
            rate = 550.
        # Beyond the joint speed bound even a straight approach cannot
        # consume the 10-unit buffer before this short plan expires.
        if d <= radius + 10. + (7*speed+9*rate)/60.:
            centers.append((x, y))
            rates.append(rate)
            radii.append(radius)
    if not target or not centers:
        return None
    gap = tap_clearances(origin, (arena["width"], arena["height"]), speed, previous,
                         centers, rates, radii)
    possible = [a for a in range(1, 9) if a not in blocked and gap[a-1] >= 3.
                and risks[a].projectile_total <= .01 and risks[a].indicator <= 0]
    if len(possible) < 2 or max(gap[a-1] for a in possible) < 6.:
        return None
    return max(possible, key=lambda a: (gap[a-1], -risks[a].total, a == previous))


def warning_shot(state, risks, exits, blocked, lag, vx, vy):
    """One Soldier input to fire between slashes or pillars, with two ways out.

    Test the stationary position and each straight exit against every
    moving shape. Each check covers the entire active animation, even the
    parts preceding the turn. This can reject a safe exit. It never credits
    killing a pursuer or relying on dodge to make a lane passable.
    """
    warnings = state.get("attack_indicators") or ()
    if (not 1 <= len(warnings) <= 24 or 0 in blocked or risks[0].indicator > 0
            or risks[0].projectile_total > .01
            or any(not 0 < (w.get("duration") or 0) <= .5
                   or not 0 <= w.get("time_to_activate", -1) <= .5 for w in warnings)):
        return False
    if len(warnings) <= 4 and all(w.get("type") == "slash_warning" and
                                  len(w.get("slash_frames") or ()) >= 2 for w in warnings):
        swept_risk, tactic = slash_risk, "slash_shot"
    elif all(w.get("type") == "circle_warning" and w.get("shape") == "circle"
             and w.get("id", "").endswith("/pillar_projectile.tscn")
             and w.get("position") and w.get("velocity") and 0 < (w.get("radius") or 0)
             and w["time_to_activate"] + w["duration"] <= .54 for w in warnings):
        swept_risk, tactic = circle_risk, "pillar_shot"
    else:
        return False
    combat = state["combat"]
    guns = [w for w in combat.get("weapons", ()) if w.get("ready")
            and not w.get("is_reloading") and w.get("id", "").startswith("weapon_revolver")]
    if not guns or not state.get("wave", {}).get("time_left"):
        return False
    player = state["player"]
    px, py = vec(player["position"])
    x, y = px + lag*vx, py + lag*vy
    reach = max(w.get("range") or 0 for w in guns)
    if not any(e.get("position") and not e.get("dead")
               and hypot(e["position"]["x"]-x, e["position"]["y"]-y) < reach-10.
               for e in state.get("enemies", ())):
        return False
    r = player.get("radius") or 21
    speed = combat.get("move_speed") or 300.
    if any(swept_risk(w, x, y, r + lag*hypot(vx, vy), 0., (0., 0.)) > 0 for w in warnings):
        return False
    # Move along the exit only after a short stop. Offset the forecast
    # back to t=0. Refuse a path that would be clipped by a wall.
    arena = state.get("arena") or {}
    end = max(w["time_to_activate"] + w["duration"] for w in warnings)
    turn = lag + .06
    clear = 0
    for a in range(1, 9):
        if (a in blocked or risks[a].indicator > 0 or risks[a].projectile_total > .05
                or exits is not None and exits[a] > .75):
            continue
        dx, dy = DIR[a] * speed
        tx, ty = x + dx*max(0., end-turn), y + dy*max(0., end-turn)
        if (min(x, tx) < 24 or max(x, tx) > (arena.get("width") or 2048)-24
                or min(y, ty) < 36 or max(y, ty) > (arena.get("height") or 1536)-12):
            continue
        if any(swept_risk(w, x-dx*turn, y-dy*turn, r, speed, DIR[a]) > 0 for w in warnings):
            continue
        clear += 1
        if clear >= 2:
            return tactic
    return False


def volley_target(state, risks, costs, lag, vx, vy):
    """Can a brief pause clear the closest pursuer before it catches Soldier?

    Estimate the first noncritical volley at the end of the input delay.
    Reserve the largest shot for a miss, and spend no damage twice. The caller
    must still find a route past every other actor before issuing a stop.
    """
    c = state.get("combat") or {}
    if (c.get("character_id") != "character_soldier" or costs is None
            or state.get("attack_indicators") or risks[0].projectile_total > .01
            or risks[0].indicator > 0 or not state.get("wave", {}).get("time_left")):
        return None
    # For spread weapons count just one pellet per gun. A volley cannot
    # rely on every pellet landing or a piercing follow-up.
    loaded = [w for w in c.get("weapons", ())
              if w.get("id", "").startswith(("weapon_revolver", "weapon_double_barrel_shotgun"))
              and w.get("ready") and not w.get("is_reloading") and (w.get("damage") or 0) > 0]
    if len(loaded) < 2:
        return None
    player = state["player"]
    px, py = vec(player["position"])
    near = []
    for e in state.get("enemies", ()):
        if e.get("dead") or not e.get("position"):
            continue
        x, y = vec(e["position"])
        dx, dy = vec(e.get("velocity"))
        radius = (player.get("radius") or 21) + (e.get("radius") or 25)
        # Auto-aim is reevaluated on a stationary physics tick. During
        # that tick the enemies still advance. Two bodies can swap order.
        gap = hypot(x-px+lag*(dx-vx)+dx/60., y-py+lag*(dy-vy)+dy/60.)
        speed = hypot(dx, dy)
        if gap < 330. or gap <= radius+.21*speed:
            near.append((gap, (gap-radius)/max(150., speed), speed, e))
    if not near:
        return None
    near.sort(key=lambda q: q[0])
    distance, eta, speed, target = near[0]
    hp = target.get("health") or 0
    if (hp <= 0 or distance > 310 or committed_dash(target) or target.get("is_boss")
            or target.get("is_elite") or target.get("boss_roster")
            or any(t < .18 for _, t, _, _ in near[1:])):
        return None
    damage = [w["damage"] for w in loaded if distance < (w.get("range") or 0)-10.]
    if len(damage) < 2 or hp > sum(damage)-max(damage):
        return None
    # Require a clear shot before contact, except in a losing footrace:
    # if even the best route lacks clearance, take one firing input
    # while still able to absorb the hit. Re-evaluate on the next frame.
    trapped = (target.get("id") in {"pursuer", "fin_alien"} and costs.min() > 1.8
               and speed >= (c.get("move_speed") or 300.) and eta > .025
               and (target.get("contact_damage") or 0) > 0
               and (player.get("health") or 0) > 1.5 * target["contact_damage"])
    if not trapped and eta < .034 + distance/1650.:
        return None
    return target


def crossing(state, velocity, measured, lag):
    """Find a shot or committed dash intersecting our current heading."""
    player = state["player"]
    px, py = vec(player["position"])
    radius = player.get("radius") or 21
    best = None
    for bullet, key in ((True, "projectiles"), (False, "enemies")):
        for obj in state.get(key, ()):
            if obj.get("dead") or not obj.get("position"):
                continue
            if bullet:
                if not obj.get("hostile", True) or obj.get("id") in (
                        "playerprojectiles", "enemyprojectiles", "projectiles"):
                    continue
            elif not committed_dash(obj):
                continue
            vx, vy = vec(obj.get("velocity"))
            if bullet and measured:
                vx, vy = measured.get(obj.get("runtime_id"), (vx, vy))
            speed = hypot(vx, vy)
            if speed < (60 if bullet else 490):
                continue
            x, y = vec(obj["position"])
            x, y = x-px, y-py
            ux, uy = vx-velocity[0], vy-velocity[1]
            eta = -(x*ux+y*uy) / max(1., ux*ux+uy*uy)
            if not lag < eta <= .34+lag:
                continue
            hit = radius + (obj.get("radius") or (16 if bullet else 25))
            if hypot(x,y) <= hit or hypot(x+eta*ux, y+eta*uy) > hit+5:
                continue
            if best is None or eta < best[0]:
                best = eta, np.array([vx/speed,vy/speed]), bullet
    return best


def sidestep(state, risks, selected, routes, costs, blocked, measured, lag, vx, vy, previous):
    """Sidestep a predicted crossing, keeping the next shot and two exits."""
    combat = state.get("combat") or {}
    char = combat.get("character_id")
    if (char not in ATTACK_BUILDS or routes is None or state.get("attack_indicators")
            or not combat.get("weapons") or not state.get("wave", {}).get("time_left")):
        return None
    threat = crossing(state, (vx, vy), measured, lag)
    if not threat:
        return None
    _, direction, bullet = threat
    safe = np.array([a not in blocked and risks[a].indicator <= 0 and risks[a].boundary_total < .05
                     and risks[a].projectile_total < .06
                     and risks[a].enemy + risks[a].enemy_path < .23 for a in range(9)])
    safe &= (routes[:, 1:] < .68).sum(axis=1) >= 2
    safe &= costs < min(.48, costs.min()+.23)
    safe[0] = False
    if previous is not None:
        safe[int(previous)] = False
    # Lateral inputs avoid retreating along a shot's line of travel.
    side = np.abs(DIR[:, 0]*direction[1]-DIR[:, 1]*direction[0])
    safe &= side >= .53
    if not safe.any():
        return None
    speed = combat.get("move_speed") or 300.
    origin = np.array(vec(state["player"]["position"])) + lag*np.array((vx, vy))
    future = origin + .17*speed*DIR
    arena = state.get("arena") or {}
    walls = [arena.get("width") or 2048., arena.get("height") or 1536.]
    safe &= np.minimum(future, walls-future).min(axis=1) >= 95
    targets = [np.array(vec(e["position"])) + (.17+lag)*np.array(vec(e.get("velocity")))
               for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    if not targets or not safe.any():
        return None
    gaps = np.linalg.norm(future[:,None] - targets, axis=2).min(axis=1)
    reach = attack_reach(combat, 180.)
    ready = [w for w in combat["weapons"] if ready_by(w, .21+lag)]
    ranges = [w.get("range") or reach for w in ready] or [reach]
    uptime = np.clip(.5 + (np.array(ranges)-gaps[:,None])/50., 0., 1.).mean(axis=1)
    if not (safe & (uptime > 0)).any():
        return None
    benefit = 1.4*uptime + .54*side - 1.8*costs
    if char == "character_soldier":
        # Resume stationary fire as soon as the crossing clears.
        benefit += .54*(routes[:, 0] < .32)
    benefit[selected] += .08
    choice = int(np.where(safe, benefit, -np.inf).argmax())
    if uptime[choice] <= 0:
        return None
    return choice, "shot_step" if bullet else "dash_step"

