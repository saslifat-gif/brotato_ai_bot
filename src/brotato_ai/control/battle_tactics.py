"""Choose the most useful of the escape routes that remain open.

The shared guard screens swept contacts. This pass predicts who auto-aim
will hit, whether other targets line up, and how many weapons will be in
range on the next turn. Never aim by sending attacks to the game.
"""
from __future__ import annotations

from math import hypot

import numpy as np

from brotato_ai.control.enemy_profiles import vec
from brotato_ai.control.risk import RISK_APPETITE
from brotato_ai.domain.actions import ACTION_VECTORS

DIR = np.array(list(ACTION_VECTORS.values()), dtype=float)
INDEX = np.arange(9)


def approach_style(combat, wave):
    """Use the current loadout for characters whose gear changes each wave."""
    char = combat.get("character_id", "").removeprefix("character_")
    names = [w.get("id", "") for w in combat.get("weapons", ())]
    if char == "cyborg":
        if wave.get("duration") and 0 < (wave.get("time_left") or 0) <= wave["duration"] * .5:
            return "turrets"
        return "minigun"
    if char == "hunter":
        return "pierce" if any("crossbow" in n for n in names) else "snipe"
    if char == "masochist" and any("ghost_axe" in n for n in names):
        return "reap"
    if char == "king" and any("pistol" in n for n in names):
        return "pistols"
    if char == "arms_dealer":
        # Equipment is replaced at every shop. Aim for a mixed pass only
        # while both types can connect, or kite with structures and slows.
        if not names or all("wrench" in n or "taser" in n for n in names):
            return "turrets"
        if combat.get("ranged_count") and not combat.get("melee_count"):
            return "kite"
    if char == "vagabond" and any(
            x in n for n in names for x in ("plank", "fireball", "launcher", "plasma_sledgehammer")):
        return "blast"
    fixed = {
        "jack": "isolate", "pacifist": "evade", "soldier": "burst", "streamer": "bank",
        "engineer": "turrets", "technomage": "turrets", "beast_master": "forage",
        "bull": "explode", "cryptid": "trees", "glutton": "fruit", "farmer": "harvest",
        "ghost": "reap", "speedy": "lance", "masochist": "retaliate", "golem": "preserve",
        "brawler": "combo", "lich": "heal_hit", "vampire": "fangs", "doctor": "medical",
        "sick": "leech", "chunky": "food", "artificer": "blast", "generalist": "mixed",
        "wounded": "shield", "fisherman": "sidestep", "baby": "sticks",
    }
    if char in fixed:
        return fixed[char]
    if any("shredder" in n or "launcher" in n for n in names):
        return "blast"
    if combat.get("melee_count"):
        return "mixed" if combat.get("ranged_count") else "sweep"
    if any("shotgun" in n for n in names):
        return "pellets"
    if any("slingshot" in n for n in names):
        return "bounce"
    return "volley"


def direct_rate(w):
    """Nominal first-target DPS for range weighting, ignoring secondary effects."""
    frames = w.get("cooldown_frames") or 0.
    if frames <= 0:
        return 0.
    crit = max(0., min(1., w.get("crit_chance", 0)))
    return (max(0, w.get("damage", 0)) * 60 / max(4, frames + 3)
            * (1 + crit * (w.get("crit_damage", 1) - 1)))


def attack_reach(combat, default):
    """Farthest distance preserving at least two thirds of direct output.

    The raw observation stores the shortest range. A wrench can be less
    than half the range of a minigun, yet it contributes very little to
    the first barrage. Keep that raw input intact for the learned policy.
    """
    weapons = combat.get("weapons", ())
    baseline = combat.get("weapon_range") or default
    if not weapons or not combat.get("ranged_count"):
        return baseline
    if all(w.get("range", baseline) == baseline for w in weapons):
        return baseline
    by_range = sorted(((w.get("range") or baseline, direct_rate(w)) for w in weapons), reverse=True)
    target = sum(d for _, d in by_range) * (2 / 3)
    if target > 0:
        for distance, rate in by_range:
            target -= rate
            if target <= 1e-6:
                return distance
    return baseline


def projected_line_hits(relative, distance, nearest, radii, reach):
    """Count enemies behind auto-aim's first target on each firing line."""
    near = distance[INDEX, nearest]
    direction = relative[INDEX, nearest] / np.maximum(1., near[:, None])
    along = np.einsum("ijk,ik->ij", relative, direction)
    across = np.abs(relative[:, :, 0]*direction[:, 1, None] - relative[:, :, 1]*direction[:, 0, None])
    overlap = np.clip((radii + 12 - across) / 18, 0., 1.)
    return (overlap * (along > near[:, None] + 5) * (along <= reach)).sum(axis=1)


def pierce_limits(weapon):
    """Guaranteed passes, additional critical passes and critical probability."""
    base = max(0, weapon.get("piercing", 0))
    fallback = 1 if "crossbow" in weapon.get("id", "") else 0
    extra = max(0, weapon.get("crit_piercing", fallback))
    return base, extra, min(1., max(0., weapon.get("crit_chance", 0.)))


def expected_passes(line, ready):
    """Count only the bodies each ready shot can pass after the first hit."""
    total = np.zeros_like(line, dtype=float)
    for weapon in ready:
        base, extra, chance = pierce_limits(weapon)
        total += ((1 - chance) * np.minimum(line, base)
                  + chance * np.minimum(line, base + extra))
    return total / max(1, len(ready))


def through_target(relative, distance, nearest, ix, radius, weapons):
    """Chance that a shot at the first body can also reach the elite."""
    near = distance[INDEX, nearest]
    ray = relative[INDEX, nearest] / np.maximum(1., near[:, None])
    along = np.einsum("ijk,ik->ij", relative, ray)
    across = np.abs(relative[:, :, 0]*ray[:, 1, None] - relative[:, :, 1]*ray[:, 0, None])
    # Count every intervening body. One pierce does not pass two blockers.
    blockers = ((along > 0) & (along < along[:, ix, None]) & (across < 35)).sum(axis=1)
    on_line = (along[:, ix] > near) & (across[:, ix] <= radius)
    chances = np.zeros(9)
    for w in weapons:
        base, extra, chance = pierce_limits(w)
        reaches = np.where(blockers <= base, 1., np.where(blockers <= base+extra, chance, 0.))
        chances += reaches * on_line * (distance[:, ix] <= w.get("range", 0))
    return chances / max(1, len(weapons))


def elite_window(combat, targets, nearest, distance, relative, remaining, style, ready):
    """Estimate finish time and score routes where auto-aim can actually connect."""
    if remaining <= 0 or style in ("turrets", "bank", "evade", "forage", "explode", "shield"):
        return None
    weapons = combat.get("weapons", ())
    reach = attack_reach(combat, 150.)
    ready = [w for w in ready if (w.get("range") or reach) >= reach]
    if not ready:
        return None
    dps = sum(direct_rate(w) for w in weapons if (w.get("range") or reach) >= reach)
    if dps <= 0:
        return None
    if style == "isolate":
        dps *= 2.25
    best = None
    for ix, entity in enumerate(targets):
        if not (entity.get("is_elite") or entity.get("is_boss") or entity.get("boss_roster")):
            continue
        hp, cap = entity.get("health") or 0, entity.get("max_health") or 0
        if (not 0 < hp <= cap or entity.get("is_attacking")
                or hypot(*vec(entity.get("velocity"))) >= 550):
            continue
        gap = distance[:, ix]
        travel = max(0., gap[0] - reach) / max(150., combat.get("move_speed") or 300)
        # Allow for dodges, shot timing and moving obstacles. Abandon a
        # finish that would need sustained perfect contact to beat the clock.
        if travel + hp / (.4 * dps) + .4 > remaining or travel > .48:
            continue
        room = max((entity.get("radius") or 40) + 65, .52 * reach)
        attack = (nearest == ix).astype(float)
        if combat.get("ranged_count") and any(
                w.get("piercing", 0) > 0 or "crossbow" in w.get("id", "") for w in ready):
            attack = np.maximum(attack, .72 * through_target(
                relative, distance, nearest, ix, entity.get("radius") or 40, ready))
        possible = (gap <= reach) & (gap >= room)
        if not (possible & (attack > 0)).any():
            continue
        finish = hp <= .30 * cap
        quality = possible * attack * ((1.7 if finish else 1.25) - .55 * np.abs(gap / reach - .8))
        if best is None or best[0].max() < quality.max():
            best = (quality, "finish_elite" if finish else "focus_elite")
    return best


def ready_by(weapon, seconds):
    """Keep the raw observation intact for the learned controller."""
    if weapon.get("is_reloading"):
        return False
    if weapon.get("ready"):
        return True
    remaining = weapon.get("cooldown_seconds")
    if remaining is None:
        remaining = weapon.get("cooldown_remaining")
        if remaining is None:
            return False
        if (weapon.get("cooldown_frames", 0) > 0
                and weapon.get("cooldown_duration") == weapon["cooldown_frames"]):
            remaining /= 60
    return 0 <= remaining <= seconds


def tree_exposure(trees, start, step, reach):
    """Proximity to a live tree on this turn and the next swing.

    Starting inside the attack radius is possible. Score the two future
    positions separately so that stepping out beats remaining in range.
    """
    offsets = np.array([vec(t) for t in trees]) - start
    def pressure(delta):
        gap = np.linalg.norm(offsets - delta[:, None], axis=2).min(axis=1)
        return np.clip((reach + 44 - gap) / 90., 0., 2.)

    return pressure(step) + .65 * pressure(2 * step)


def swing_edge(relative, nearest, near, reach):
    """Follow the outside of a swing arc. A side step buys another attack
    without running through the target or pulling out of range entirely.
    """
    radial = np.einsum("ij,ij->i", DIR, relative[INDEX, nearest]) / np.maximum(near, 1.)
    within = np.clip(1. - np.abs(near - .88 * reach) / max(32., .40*reach), 0., 1.)
    return within * (1. - .55*radial**2)


def buffer_window(enemies, nearest, distance, ready, routes):
    """Find angles where auto-aim can remove a Buffer with one volley.

    Require a clear nearest target and enough noncritical damage from
    weapons in range. Never count penetration, explosions, or future
    shots. The regular lane and impact forecasts still apply.
    """
    if routes is None or not any(e.get("id") == "buffer" for e in enemies):
        return None
    openings = np.zeros(9, dtype=bool)
    for a, ix in enumerate(nearest):
        e = enemies[ix]
        hp = e.get("health") or 0
        if (e.get("id") != "buffer" or hp <= 0 or e.get("is_attacking")
                or (routes[a, 1:] < .65).sum() < 2):
            continue
        gap = distance[a, ix]
        if len(enemies) > 1 and np.partition(distance[a], 1)[1] < gap + 15:
            continue
        damage = sum(w["damage"] for w in ready if (w.get("range") or 0) >= gap+10)
        openings[a] = damage >= hp
    return openings


def tactical_move(state, risks, original, costs, routes, previous, *, lag, collecting=False):
    """Return an input and reason only when the build improves a safe turn."""
    combat = state.get("combat") or {}
    weapons = combat.get("weapons") or ()
    wave = state.get("wave") or {}
    style = approach_style(combat, wave)
    if style == "turrets" and not state.get("turrets"):
        style = "volley" if combat.get("ranged_count") else "preserve"
    if (not combat.get("character_id") or not wave.get("time_left") or state.get("attack_indicators")
            or style in ("bank", "burst", "explode") or risks[original].indicator > 0
            or costs[original] > .65*RISK_APPETITE or risks[original].projectile_total > .06*RISK_APPETITE):
        return None
    player = state["player"]
    maximum = player.get("max_health") or 0
    health = (player.get("health") or 0) / max(1, maximum)
    healing = style in ("heal_hit", "medical", "leech", "fangs") and health < .95
    shield = style == "preserve" and any("spiky_shield" in w.get("id", "") for w in weapons)
    # Golem cannot regain HP. When ordinary hits take it below half,
    # use the increased speed to skim the pack without a second hit.
    fangs = style == "fangs" and any("spiky_shield" in w.get("id", "") for w in weapons)
    protected = (shield or fangs) and player.get("health", 0) >= 28
    minimum = .36 if protected else .47 if healing else .67
    if health < minimum / RISK_APPETITE or not maximum:
        return None
    enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    protect_trees = (style == "trees" and state.get("trees") and combat.get("melee_count")
                     and not combat.get("ranged_count"))
    dense_pass = len(enemies) > 42
    if not enemies and not protect_trees:
        return None
    if dense_pass:
        # Vampire only heals on hits. Keep an attack at shield range
        # available during a crowded wave if two moving exits remain.
        # Reserve two contacts without taking credit for future heals.
        stats = combat.get("hud_stats") or {}
        if (not fangs or not healing or not protected or len(enemies) > 64
                or stats.get("lifesteal", 0) <= 0 or routes is None
                or sum("spiky_shield" in w.get("id", "") for w in weapons) < 4
                or any(e.get("contact_damage") is None for e in enemies)):
            return None
        from brotato_ai.control.trades import hit_price
        worst = max(hit_price(e, stats.get("armor", 0)) for e in enemies)
        if player["health"] <= 2 * worst:
            return None
    safe = np.array([risks[a].indicator <= 0 and risks[a].projectile_total <= .025*RISK_APPETITE
                     and risks[a].boundary_total <= .05*RISK_APPETITE
                     and risks[a].enemy_total <= min(.22*RISK_APPETITE, risks[original].enemy_total + .05*RISK_APPETITE)
                     for a in range(9)])
    safe &= costs <= min(.38*RISK_APPETITE, costs[original] + .09*RISK_APPETITE)
    if routes is not None:
        # A narrow opening with no second exit isn't an attack opportunity.
        exits = routes[:, 1:] if dense_pass else routes
        safe &= (exits < .65*RISK_APPETITE).sum(axis=1) >= 2
    if dense_pass:
        safe &= costs <= costs[original] + 1e-6
    safe[0] = False
    if previous:
        safe &= DIR @ DIR[int(previous)] >= -.01
    safe[original] = False
    if not safe.any():
        return None

    ready = [w for w in weapons if ready_by(w, .17 + lag) and w.get("damage", 0) > 0]
    defensive = style in ("evade", "shield", "preserve", "forage", "turrets")
    if not ready and not defensive and not protect_trees:
        return None
    speed = combat.get("move_speed") or 300.
    pos = np.asarray(vec(player["position"]))
    dt = .17
    drift = speed * DIR[int(previous)] if previous is not None else np.asarray(vec(player.get("velocity")))
    paths = pos + lag*drift + dt*speed*DIR
    area = state.get("arena") or {}
    walls = np.array([area.get("width") or 2048, area.get("height") or 1536])
    safe &= (np.minimum(paths, walls-paths).min(axis=1) >= 105)
    if style == "trees":
        # Preserve trees even in a gap between packs. Reroute only if
        # continuing straight could swing at one before the next turn.
        reach = max((w.get("range") or 0 for w in weapons if ready_by(w, .34 + lag)), default=0)
        if reach and protect_trees and not any(e.get("is_boss") or e.get("is_elite")
                                                or e.get("boss_roster") for e in enemies):
            loss = tree_exposure(state["trees"], pos + lag*drift, dt*speed*DIR, reach)
            if loss[original] > .12:
                if enemies:
                    future = np.array([vec(e["position"]) for e in enemies])
                    future += (dt + lag)*np.array([vec(e.get("velocity")) for e in enemies])
                    gap = np.linalg.norm(future - paths[:, None], axis=2)
                    clearance = gap - [e.get("radius") or 22 for e in enemies]
                    safe &= clearance.min(axis=1) >= (player.get("radius") or 21) + 45
                price = loss + costs + .32 * (1 - DIR @ DIR[int(original)])
                best = int(np.where(safe, price, np.inf).argmin())
                if safe[best] and price[best] + (.48 if collecting else .18) < price[original]:
                    return best, "trees"
            # A pass to line up a swing must not undo tree protection.
            safe &= loss <= loss[original] + .05
        if not ready or not enemies or not safe.any():
            return None
        style = "sweep" if combat.get("melee_count") else "volley"
    centers = np.array([vec(e["position"]) for e in enemies])
    centers += (dt + lag)*np.array([vec(e.get("velocity")) for e in enemies])
    relative = centers - paths[:, None]
    distance = np.linalg.norm(relative, axis=2)
    nearest = distance.argmin(axis=1)
    near = distance[INDEX, nearest]
    radii = np.array([e.get("radius") or 22 for e in enemies])
    clearance = (distance-radii).min(axis=1) - (player.get("radius") or 21)
    safe &= clearance >= (58 if defensive else 34) / RISK_APPETITE
    if not safe.any():
        return None
    elite = any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies)
    arc = None
    if elite and not defensive:
        if health < .80 / RISK_APPETITE or len(enemies) > 25 or not ready:
            return None
        opportunity = elite_window(combat, enemies, nearest, distance, relative, wave["time_left"], style, ready)
        if opportunity is None:
            return None
        utility, style = opportunity
    elif defensive:
        # Encourage width and multiple exit routes, especially for a life
        # bar that cannot recover. Avoid approaching the current pack.
        utility = np.clip(clearance/190, 0., 1.8)
        if shield and not elite and ready:
            reach = attack_reach(combat, 150.)
            arc = swing_edge(relative, nearest, near, reach)
            safe &= clearance >= (68 if health <= .50 else 58)
            utility += (1.65 if health <= .50 else 1.35) * arc
        if style == "turrets" and state.get("turrets"):
            placements = np.array([vec(t) for t in state["turrets"]])
            gap = np.linalg.norm(paths[:, None]-placements, axis=2)
            # Keep a route through overlapping fields of fire. Extra
            # structures have diminishing value next to a crowded wall.
            coverage = np.clip((410-gap)/220, 0., 1.).sum(axis=1)
            utility += .9 * np.log1p(coverage)
        if style == "forage" and not (combat.get("tactic_items") or {}).get("item_lootworm"):
            drops = [vec(d["position"]) for d in state.get("pickups", ())
                     if d.get("category") == "material" and d.get("position")]
            if drops:
                utility += .55*np.clip(1.-np.linalg.norm(paths[:, None]-drops, axis=2)/195, 0., 1.).sum(axis=1)
    else:
        reach = max(85., attack_reach(combat, 175.))
        ranges = np.array([w.get("range") or reach for w in ready])
        available = np.clip(.5 + (ranges - near[:, None])/48., 0., 1.)
        if style == "minigun" and combat.get("melee_count"):
            rates = np.array([direct_rate(w) for w in ready])
            uptime = available @ rates / rates.sum() if rates.sum() else available.mean(axis=1)
        else:
            uptime = available.mean(axis=1)
        utility = uptime - .6*np.clip((near-reach)/180., 0., 1.5)
        if style in ("pierce", "pistols"):
            line = projected_line_hits(relative, distance, nearest, radii, max(ranges))
            utility += expected_passes(line, ready) * uptime
            utility -= .65 * np.abs(near/reach - .70)
            if style == "pistols":
                drops = [vec(d["position"]) for d in state.get("pickups", ())
                         if d.get("category") == "material" and d.get("position")]
                if drops:
                    gaps = np.linalg.norm(paths[:, None]-drops, axis=2)
                    utility += .5 * np.minimum(3., np.clip(1.-gaps/160., 0., 1.).sum(axis=1))
        elif style in ("blast", "bounce"):
            packed = np.linalg.norm(centers - centers[nearest, None], axis=2)
            radius = 180.
            if combat.get("character_id") == "character_artificer":
                # The cluster radius is a heuristic. Elemental damage
                # increases the size of blasts, not the shot's range.
                elemental = (combat.get("hud_stats") or {}).get("elemental_damage") or 0.
                radius *= min(2.5, max(.5, 1.+.04*elemental))
                # A Shredder gets another explosion roll on each pierce.
                # Keep a line through the pack while the first hit stays
                # in reach. No extra passes for a non-piercing launcher.
                if any(w.get("piercing", 0) > 0 for w in ready):
                    line = projected_line_hits(relative, distance, nearest, radii, reach)
                    utility += .55 * uptime * expected_passes(line, ready)
            utility += .4*uptime*np.minimum(4., np.clip(1.-packed/radius, 0., 1.).sum(axis=1))
        elif style in ("combo", "reap", "retaliate", "mixed", "sweep", "fangs", "lance", "sticks",
                       "food") or (style == "heal_hit" and combat.get("melee_count")):
            sweep = min(ranges) if style == "mixed" else reach
            pack = np.clip(.5 + (sweep-distance)/58, 0., 1.).sum(axis=1)
            utility += (.56 if style in ("combo", "reap", "fangs") else .36)*np.minimum(pack, 4.)
            if style in ("combo", "retaliate", "fangs", "mixed", "heal_hit", "sticks", "food"):
                utility += .88 * swing_edge(relative, nearest, near, sweep)
            if style == "reap" and combat.get("character_id") == "character_masochist":
                # Prefer a tangential swing and a weak nearest target
                # when the axe itself is ready. Never assume a kill for
                # safety or count a future stack in the contact budget.
                utility += .88 * swing_edge(relative, nearest, near, sweep)
                axes = [g for g in ready if "ghost_axe" in g.get("id", "")]
                if axes:
                    hp = np.array([e.get("health") or 0 for e in enemies])[nearest]
                    hit = np.maximum.reduce([np.where(near <= (g.get("range") or sweep),
                                                      g["damage"], 0) for g in axes])
                    utility += .75*((hp > 0) & (hit >= hp))
            if style == "sticks":
                # Baby can have many more than six swinging weapons.
                # With enough ready, skim the outer edge of a broad pack.
                utility += .2 * np.minimum(pack, min(len(ready), 8))
            if style == "lance":
                utility += .48 * np.einsum("ij,ij->i", DIR, relative[INDEX, nearest]) / np.maximum(near, 1.)
        elif style == "pellets":
            utility += .65 * np.clip(1.-near/reach, 0., 1.)
        elif style in ("isolate", "snipe", "kite"):
            utility += .65 * np.clip(clearance/260., 0., 1.)
            utility -= .9 * np.abs(near/reach - (.85 if style == "snipe" else .75))
            if style == "isolate" and len(enemies) > 1:
                second = np.partition(distance, 1, axis=1)[:, 1]
                utility += .5 * np.clip((second-near)/170., 0., 1.)
        if healing:
            # Lich triggers damage on a heal. Lifesteal weapons need shots
            # to connect. Keep escape room even while maximizing contacts.
            utility += (1.6 if style == "heal_hit" else 1.1) * (1-health) * uptime
            safe &= clearance >= 48
        if not healing and wave.get("number", 0) > 10 and style == "volley":
            return None
    # Avoid flipping directions for a marginal gain or needlessly dropping
    # a material route. A healthy elite finish is an exception to collecting.
    utility = RISK_APPETITE*utility - costs
    utility -= .15*(1 - DIR @ DIR[int(original)])
    # A small tie-break for a threat that can speed up future pursuers.
    # Leave collecting, character mechanics and elite fights alone. Never
    # take a more dangerous lane to hunt a fleeing enemy.
    turn = None
    if (not defensive and not elite and not collecting and health >= .8
            and 16 <= wave.get("number", 0) < 20 and wave["time_left"] > 4
            and style not in ("trees", "retaliate", "fangs", "heal_hit") and ready):
        turn = buffer_window(enemies, nearest, distance, ready, routes)
        if turn is not None:
            turn &= costs <= costs[original] + 1e-6
            utility += .42 * turn
    best = int(np.where(safe, utility, -np.inf).argmax())
    if not safe[best]:
        return None
    if arc is not None and arc[best] > .2:
        style = "shield_kite"
    if turn is not None and turn[best] and not turn[original]:
        style = "buffer_shot"
    threshold = .65 if collecting and style != "finish_elite" else .24
    return (best, style) if utility[best] > utility[original] + threshold else None

