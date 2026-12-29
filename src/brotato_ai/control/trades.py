"""Value one deliberate hit, keeping an escape after paying for it."""
from __future__ import annotations

from math import ceil, hypot

import numpy as np

from brotato_ai.control.battle_tactics import DIR, ready_by
from brotato_ai.control.enemy_profiles import vec
from brotato_ai.control.risk import RISK_APPETITE
from brotato_ai.domain.bull import blast_estimate

SPECIAL = {"character_bull", "character_masochist", "character_lich"}
WEAK = {"baby_alien", "helmet_alien", "chaser", "fin_alien"}


def _major(e):
    return e.get("is_boss") or e.get("is_elite") or e.get("boss_roster")


def _support_target(enemy, damage):
    """Only count a support body if one conservative blast covers its HP."""
    return (enemy.get("id") in ("buffer", "spitter") and not _major(enemy)
            and 0 < (enemy.get("health") or 0) <= .85 * damage)


def recovery_rate(stats):
    """Passive HP/s only. Do not spend a hoped-for lifesteal or dodge."""
    regen = stats.get("hp_regeneration", 0)
    return (regen + 1.25) / 11.25 if regen > 0 else 0.


def hit_price(enemy, armor):
    """Round up so that the budget covers a high roll after armor."""
    damage = enemy.get("contact_damage") or 0.
    if damage <= 0:
        return 0
    return max(1, ceil(damage * (1 - armor / (15 + abs(armor)))))


def stack_seconds(damage_pct, seconds_left, hits=1):
    """Time saved by +5 points per Masochist hit at fixed attack uptime.

    Spend one trajectory horizon on the approach. For the remaining
    time, the new damage multiplier is (100 + 5*hits + damage_pct) / 100.
    Value the extra output in seconds at that new rate. This is an
    estimate before rounding, overkill and subsequent damage stacks.
    """
    gain = 5. * hits
    return max(0., seconds_left - .54) * gain / max(5., 100. + gain + damage_pct)


def closing_burst(state):
    """Can the nearby pack spend our escape reserve in the last turn?

    The wave-16 Scissors loss cost 60 HP in 1.97 seconds. Price up to
    four contacts near the player and only credit passive recovery.
    """
    wave = state.get("wave") or {}
    left = wave.get("time_left")
    if ((wave.get("number") or 0) < 14 or left is None or not 0 < left <= 10
            or state["combat"].get("character_id") != "character_masochist"):
        return False
    player, enemies = state["player"], state.get("enemies") or ()
    if not player.get("position") or len(enemies) < 20:
        return False
    stats = state["combat"].get("hud_stats") or {}
    x, y = vec(player["position"])
    prices = []
    for e in enemies:
        if e.get("dead") or not e.get("position"):
            continue
        ex, ey = vec(e["position"])
        if hypot(ex-x, ey-y) <= 340:
            prices.append(hit_price(e, stats.get("armor", 0)))
    budget = player["health"] - .20*player["max_health"] + min(2., left)*recovery_rate(stats)
    return len(prices) >= 3 and sum(sorted(prices)[-4:]) >= budget


def cleared_group(combat, nearby, target, limit):
    """Estimate bodies cleared by the first blast, never a chain reaction.

    Count only easy kills close to the projected point of impact. Even a
    predicted kill must be affordable as the *first* hit. A bruiser or a
    projectile always stays in the escape calculation.
    """
    body, goal, gap = target
    cleared = {id(body)}
    if combat.get("character_id") != "character_bull":
        return cleared
    stats = combat.get("hud_stats") or {}
    damage = .85 * blast_estimate(stats)
    origin = goal * max(0., 1.-((body.get("radius") or 22)+21)/max(1., gap))
    for e, offset, _, pace in nearby:
        if (e.get("id") in WEAK and not e.get("is_charging") and not e.get("is_attacking")
                and pace <= 480 and 0 < (e.get("health") or 0) <= damage
                and 0 < hit_price(e, stats.get("armor", 0)) <= limit
                and hypot(*(offset-origin)) < 132):
            cleared.add(id(e))
    return cleared


def second_contact(state, enemies, nearby, target, limit):
    """When stacks are scarce, price both enemies at the edge of one swing.

    On a 26 HP Scissors build, two four-point hits can be recovered in
    under three seconds at 30 regeneration. A nearby charging enemy must
    still be in the route matrix. We don't count on invulnerability frames.
    """
    combat = state["combat"]
    if combat.get("character_id") != "character_masochist":
        return None
    stats = combat["hud_stats"]
    if (state["wave"]["number"] > 12 or stats["percent_damage"] >= -25
            or sum(ready_by(w, .21) for w in combat["weapons"]) < 2):
        return None
    hp, cap = state["player"]["health"], state["player"]["max_health"]
    armor = stats.get("armor", 0)
    worst = max(hit_price(e, armor) for e in enemies)
    body, goal, _ = target
    reserve = max(.55*cap, 2*worst)
    budget = min(.36*cap, hp-reserve, 4*recovery_rate(stats))-hit_price(body, armor)
    if budget < 1:
        return None
    options = []
    for e, delta, _, pace in nearby:
        if (e is body or e.get("id") not in WEAK or e.get("is_attacking")
                or e.get("is_charging") or pace > 480):
            continue
        price = hit_price(e, armor)
        gap = hypot(*(delta-goal))
        if 0 < price <= min(limit, budget) and gap < 105.:
            options.append((gap, e))
    return min(options, key=lambda x: x[0])[1] if options else None


def pack_limit(state, enemies, limit):
    """Per-hit ceiling for a short pass through a weak pack.

    The shortest consecutive contact interval in the first two Scissors
    runs was 204 ms. Budget three hits over our 540 ms horizon and reprice
    every frame. This is an exposure estimate, not an immunity guarantee.
    """
    combat, player, wave = state["combat"], state["player"], state["wave"]
    char = combat["character_id"]
    if char not in ("character_bull", "character_masochist") or limit <= 0:
        return 0.
    hp, cap = player["health"], player["max_health"]
    stats = combat.get("hud_stats") or {}
    bull = char == "character_bull"
    if not bull and (wave["number"] > 10 or stats.get("percent_damage", 0) >= -25):
        return 0.
    if hp < (.72 if bull else .84) * cap / RISK_APPETITE:
        return 0.
    worst = max(hit_price(e, stats.get("armor", 0)) for e in enemies)
    reserve = max(1., max((.43 if bull else .52) * cap, 2*worst) / RISK_APPETITE)
    window = RISK_APPETITE * (6. if bull else 5.)
    if not bull and hp == cap and stats["percent_damage"] <= -45:
        # Three 5-HP hits need 6.43 s to repay at 25 regen. Only
        # stretch the budget if the three stacks could save that much
        # attack time. Revert as soon as any damage gets through.
        saved = stack_seconds(stats["percent_damage"], wave["time_left"], hits=3)
        window = max(window, min(7.5, saved))
    seconds = min(window, wave["time_left"]-1.)
    # Reassess the whole commitment after the first hit, including
    # unrecovered HP from the previous pass.
    spend = min(hp-reserve, seconds*recovery_rate(stats) - (cap-hp))
    return max(0., min(limit, spend/3))


def trade_limit(state, enemies):
    """Max cost of one contact, conditional on a character-specific payout.

    The health reserve and repayment periods are policy choices. At low
    health an open route to a pack can still be used to *attack* it.
    """
    player, combat, wave = state["player"], state["combat"], state.get("wave") or {}
    hp, cap = player.get("health") or 0, player.get("max_health") or 0
    number, left = wave.get("number") or 0, wave.get("time_left") or 0
    char = combat.get("character_id")
    if (char not in SPECIAL or cap <= 0 or not 1 <= number < 20 or left < 1.2
            or state.get("attack_indicators") or not enemies):
        return 0.
    majors = [e for e in enemies if _major(e)]
    if left < 3 and (char != "character_bull" or number > 10 or hp < cap or majors
                     or any(b.get("hostile", True) and not b.get("dead")
                            for b in state.get("projectiles", ()))):
        return 0.
    if majors:
        # A 95 HP Buffer can turn a 552 HP Pursuer into a 1379 HP one.
        # An elite on the far side must not freeze all profitable contacts.
        # Keep it and the projectiles in the swept escape calculation.
        if (char != "character_bull" or hp < cap / RISK_APPETITE or left < 6
                or not player.get("position")):
            return 0.
        x, y = vec(player["position"])
        reach = .54 * (combat.get("move_speed") or 450) + (player.get("radius") or 21)
        for e in majors:
            if not e.get("position"):
                return 0.
            bx, by = vec(e["position"])
            active = e.get("is_charging") or e.get("is_attacking")
            if hypot(bx-x, by-y) <= reach*(1. if active else 1./RISK_APPETITE) + (e.get("radius") or 56):
                return 0.
    stats, items = combat.get("hud_stats") or {}, combat.get("tactic_items") or {}
    gear = combat.get("weapons") or ()
    healing = recovery_rate(stats)
    passive = any(items.get("item_"+i) for i in ("blood_donation", "bloody_hand", "blood_bag"))
    if passive or healing <= 0:
        return 0.
    if char == "character_bull":
        if gear or hp < max(12, cap * (.64 if number < 12 else .77)) / RISK_APPETITE:
            return 0.
        fraction, seconds, reserve = .24, 5., .43 if number < 12 else .54
        if left < 3:
            # Leave one approach horizon, then require enough remaining
            # time to repay the entire hit. At 26 regen and 1.5 s left
            # that buys 2 HP. Any damage ends this full-health pass.
            fraction, seconds = .10, left - .54
    elif char == "character_masochist":
        damage = stats.get("percent_damage")
        if (hp < max(16, .77 * cap) or left < 5 or number > 18 or closing_burst(state)
                or damage is None or damage >= 0 and hp < cap
                or not any(w.get("id", "").startswith(("weapon_scissors", "weapon_circular_saw",
                                                       "weapon_ghost_axe", "weapon_ghost_flint"))
                           for w in gear)):
            return 0.
        # The first stack at -75% adds a fifth of current output. When
        # fully healed we can fund one stronger contact. Past zero, only
        # trade after a full recovery, and shorten the window as the
        # relative gain falls. The same two-hit reserve still applies.
        fraction = .19
        # While rebuilding from a penalty, keep the full recovery
        # window so the stack can restore damage on subsequent swings.
        saved = stack_seconds(damage, left)
        seconds = 4.5 if damage < 0 else min(4.5, saved)
        if hp == cap and damage <= -45:
            # 13 armor and 23 regen repay one 18-damage helmet hit in
            # 4.64 s. At full HP, pay the difference only if the extra
            # stack can save at least as much time on subsequent attacks.
            # An extended repayment cannot justify a heavy hit. Keep
            # the original budget for builds with fast regeneration.
            seconds = max(seconds, min(6., saved, .20*cap/healing))
        if number >= 14:
            seconds = min(seconds, saved)
        reserve = .55
    else:
        teeth = [w for w in gear if "sharp_tooth" in w.get("id", "")]
        if (hp < max(cap, 35) or number > 16 or left < 7 or len(teeth) < 4
                or sum(ready_by(w, .21) for w in teeth) < 2
                or stats.get("lifesteal", 0) < 10 or healing < 1.):
            return 0.
        # At base regen, four seconds only buys 4 HP. By wave 7 even
        # a baby can cost 6. A small deficit can fund multiple distinct
        # heal attacks. Never plan a second hit before full recovery.
        fraction, seconds, reserve = .16, min(10., left-2.), .70
    # Even a fully recoverable hit can strand us if a second attacker is
    # close. Keep the greater of the fractional reserve and two more hits.
    worst = max(hit_price(e, stats.get("armor", 0)) for e in enemies)
    ceiling = fraction*cap
    if char == "character_masochist" and hp == cap and damage < 0:
        # The opponent's damage is rounded up to a whole HP. Use the same
        # unit for the policy cap but never round up available healing.
        # At 47 HP the old 19% budget was 8.93 even when a 9 HP
        # stack could save more time than it would take to regenerate.
        raised = ceil(.25*cap)
        ceiling = raised if damage <= -45 else max(ceiling, min(raised, saved*healing))
    if majors:
        return max(0., min(.15*cap*RISK_APPETITE, hp-max(1., 3*worst/RISK_APPETITE),
                           3*healing*RISK_APPETITE))
    repay = seconds if left < 3 else min(seconds*RISK_APPETITE, left-1)
    buffer = max(1., max(reserve*cap, 2*worst) / RISK_APPETITE)
    return max(0., min(ceiling*RISK_APPETITE, hp-buffer, healing*repay))


def paid_contact(state, risks, blocked, motion, previous, interval_ms, *, choices=None):
    """Re-plan the next turn with one affordable contact allowed.

    Model surviving neighbours, projectiles, walls and charge forecasts.
    """
    from brotato_ai.control.trajectory import input_lead, route_matrix
    enemies = [e for e in state.get("enemies", ()) if not e.get("dead") and e.get("position")]
    limit = trade_limit(state, enemies)
    if limit < 1:
        return None
    combat = state["combat"]
    char = combat["character_id"]
    bull = char == "character_bull"
    lich = char == "character_lich"
    speed = max(150., combat.get("move_speed") or 300.)
    armor = (combat.get("hud_stats") or {}).get("armor", 0)
    major_wave = bull and any(_major(e) for e in enemies)
    blast = blast_estimate(combat.get("hud_stats") or {}) if bull else 0.
    closing = state["wave"]["time_left"] < 3
    pack = 0. if closing else pack_limit(state, enemies, limit)
    lag, vx, vy = input_lead(state, previous, interval_ms)
    origin = np.array(vec(state["player"]["position"])) + lag * np.array((vx, vy))
    # Bull has no swing to aim at a tree. Only credit a tree near the
    # predicted *contact point* of an otherwise affordable early hit.
    # A fruit drop or healing is never added to the health budget.
    trees = ()
    if bull and not major_wave and state["wave"]["number"] <= 10:
        trees = [np.array(vec(t))-origin for t in state.get("trees", ())]
    nearby = []
    for e in enemies:
        direction = vec(e.get("velocity"))
        offset = np.array(vec(e["position"])) - origin + (.17 + lag) * np.array(direction)
        distance = hypot(*offset)
        if distance <= ((1.25 if pack >= 1 else .65) if bull else .46) * speed + 88:
            nearby.append((e, offset, distance, hypot(*direction)))
    ranked = []
    for e, delta, distance, pace in nearby:
        price = hit_price(e, armor)
        support = bull and _support_target(e, blast)
        if (not 0 < price <= limit or e.get("is_charging") or e.get("is_attacking")
                or pace > (780 if bull else 480) or _major(e)
                or e.get("id") not in WEAK and not support and not (bull and e.get("id") == "pursuer")):
            continue
        if lich and distance > (combat.get("weapon_range") or 150):
            continue
        if closing and (e.get("id") not in WEAK or distance > .54 * speed
                        or not 0 < (e.get("health") or 0) <= .85 * blast):
            continue
        score = distance + 32*price/limit
        if bull:
            # Prefer the edge of a group over an isolated explosion.
            score -= RISK_APPETITE*32*min(3, sum(hypot(*(d-delta)) <= 165 for _, d, _, _ in nearby)-1)
            if trees:
                point = delta * max(0., 1.-((e.get("radius") or 22)+21)/max(1., distance))
                if any(hypot(*(tree-point)) <= 132. for tree in trees):
                    score -= RISK_APPETITE*32
            if support:
                score -= RISK_APPETITE*(96 if e["id"] == "buffer" else 58)
            if price <= pack:
                score -= 70
        ranked.append((score, (e, delta, distance)))
    # A projectile across the nearest cluster need not block one on
    # the other side. Keep just one expensive route solve per decision.
    search = bull
    ranked.sort(key=lambda row: row[0])
    for index, (_, target) in enumerate(ranked[:4 if search else 1]):
        body, goal, gap = target
        if index and not 0 < (body.get("health") or 0) <= .85 * blast:
            continue
        allow_pack = hit_price(body, armor) <= pack and body.get("id") in WEAK
        allowed = np.array([a not in blocked and risks[a].projectile_total <= (
                                RISK_APPETITE*(.10 if allow_pack else .035) if bull else 0)
                            and risks[a].indicator <= 0 and risks[a].boundary_total <= RISK_APPETITE*(.14 if bull else .05)
                            for a in range(9)])
        distance = np.linalg.norm(goal - .17*speed*DIR, axis=1)
        brace = (not bull and gap <= .72*(combat.get("weapon_range") or 150.)
                 and len(nearby) == 1 and any(w.get("ready") for w in combat["weapons"]))
        allowed[1:] &= distance[1:] < gap - min(22., .35*gap)
        allowed[0] &= gap <= 50 or brace
        if brace:
            distance[0] = 0
        if allowed.any():
            break
    else:
        return None
    priced = cleared_group(combat, nearby, target, limit)
    companion = second_contact(state, enemies, nearby, target, limit)
    if companion is not None:
        priced.add(id(companion))
    if allow_pack:
        # The previous controller demanded two completely contact-free
        # continuations in the middle of a cheap pack. On Bull that lost
        # most early income. Keep all charges and dangerous bodies in play.
        ceiling = 2*blast if bull else np.inf
        for e, offset, _, pace in nearby:
            if (e.get("id") in WEAK and not e.get("is_charging") and not e.get("is_attacking")
                    and pace <= 480 and 0 < hit_price(e, armor) <= pack
                    and 0 < (e.get("health") or 0) <= ceiling
                    and hypot(*(offset-goal)) <= 220):
                priced.add(id(e))
    others = dict(state, enemies=[e for e in enemies if id(e) not in priced])
    matrix = route_matrix(others, motion, previous, interval_ms=interval_ms)
    if matrix is not None:
        exits = np.partition(matrix[:, 1:], 1, axis=1)[:, 1]
        allowed &= exits < .85*RISK_APPETITE
        distance += (52 / RISK_APPETITE) * exits
    if not allowed.any():
        return None
    action = int(np.where(allowed, distance, np.inf).argmin())
    if choices is not None:
        # Each one closes on the same target within the same HP budget.
        choices.update(int(a) for a in np.flatnonzero(allowed))
    if action == 0 and brace:
        return 0, "lich_guard" if lich else "brace"
    if not bull and len(priced) > 1:
        return action, "pack_stack" if len(priced) > 2 else "double_stack"
    if len(priced) > 1:
        return action, "pack_blast"
    if bull and body.get("id") in ("buffer", "spitter"):
        return action, "support_blast"
    if major_wave:
        return action, "elite_blast"
    return action, "detonate" if bull else "heal_trade" if lich else "stack"


def material_run(state, risks, original, costs, routes, previous, lag, blocked):
    """Compare expected pickups and weapon uptime through the next two turns."""
    player, combat = state["player"], state.get("combat") or {}
    char, wave = combat.get("character_id"), state.get("wave") or {}
    maximum = player.get("max_health") or 0.
    hp = player.get("health") or 0.
    if (not char or not maximum or hp < .72*maximum or not state.get("pickups")
            or not 1 <= wave.get("number", 0) <= 19 or not wave.get("time_left")
            or state.get("attack_indicators") or risks[original].indicator > 0
            or costs[original] > .75 or char in (
                "character_streamer", "character_soldier", "character_cryptid",
                "character_pacifist", "character_wounded", "character_engineer",
                "character_technomage", "character_beast_master", "character_hunter")):
        return None
    enemies = [e for e in state.get("enemies", ()) if e.get("position") and not e.get("dead")]
    if any(e.get("is_boss") or e.get("is_elite") or e.get("boss_roster") for e in enemies):
        return None
    stats = combat.get("hud_stats") or {}
    golem = char == "character_golem"
    # Four seconds of regeneration is the maximum credit. Never use this
    # to admit an actual collision. Budgeted contacts are handled separately.
    headroom = 0. if golem else min(1., min(4., wave["time_left"])*recovery_rate(stats)/(.16*maximum))
    allowance = RISK_APPETITE*(.08 + .38*headroom)
    safe = np.array([a not in blocked and risks[a].indicator <= 0
                     and risks[a].projectile_total <= .01*RISK_APPETITE and risks[a].boundary_total < .04*RISK_APPETITE
                     and risks[a].enemy_total < RISK_APPETITE*(.10 + .12*headroom) for a in range(9)])
    safe &= costs < min(.70*RISK_APPETITE, costs[original]+allowance)
    if routes is not None:
        safe &= (routes[:, 1:] < RISK_APPETITE*(.52 + .37*headroom)).sum(axis=1) >= 2
    if previous:
        safe &= DIR @ DIR[int(previous)] >= -.01
    safe[0] = safe[original] = False
    if not safe.any():
        return None
    speed = max(150., combat.get("move_speed") or 300.)
    drift = speed*DIR[int(previous)] if previous is not None else np.array(vec(player.get("velocity")))
    pos = np.asarray(vec(player["position"])) + lag*drift
    loot = [(vec(d["position"]), min(10., max(1., d.get("material_value") or 1)))
            for d in state["pickups"] if d.get("category") == "material" and d.get("position")]
    if not loot:
        return None
    places, values = zip(*loot)
    delta = np.array(places) - pos
    start_gap = np.linalg.norm(delta, axis=1)
    near = (start_gap > 30.) & (start_gap < 350.)
    if not near.any():
        return None
    delta = delta[near]
    projected = np.clip(DIR @ delta.T, 0., min(.36, wave["time_left"])*speed)
    gaps = np.linalg.norm(delta - DIR[:, None]*projected[:, :, None], axis=2)
    income = np.clip(1.-gaps/118., 0., 1.) @ np.sqrt(np.array(values)[near])
    if income[safe].max() < income[original]+.32:
        return None
    paths = pos + .17*speed*DIR
    area = state.get("arena") or {}
    extent = np.array([area.get("width") or 2048, area.get("height") or 1536])
    safe &= np.minimum(paths, extent-paths).min(axis=1) >= 105.
    output = np.zeros(9)
    if enemies:
        target = np.array([vec(e["position"]) for e in enemies])
        target += (.17+lag)*np.array([vec(e.get("velocity")) for e in enemies])
        gap = np.linalg.norm(target-paths[:, None], axis=2)
        clearance = (gap - [e.get("radius") or 22 for e in enemies]).min(axis=1)
        safe &= clearance >= (player.get("radius") or 21) + (60. if golem else 33.)
        ready = [w for w in combat.get("weapons", ()) if ready_by(w, .17+lag) and (w.get("damage") or 0) > 0]
        if ready:
            ranges = np.array([w.get("range") or combat.get("weapon_range") or 150 for w in ready])
            damage = np.array([w["damage"] for w in ready])
            shots = np.clip(.5 + (ranges-gap.min(axis=1)[:, None])/48., 0., 1.)
            output = (shots @ damage) / damage.sum()
            if combat.get("melee_count") and not combat.get("ranged_count"):
                extra = np.clip(.5+(min(ranges)-gap)/48., 0., 1.).sum(axis=1)-1.
                output += .25*np.clip(extra, 0., 3.)
            safe &= output >= output[original]-.22
    if not safe.any():
        return None
    # A stack of materials needn't be worth a whole volley. Diminishing
    # returns also keep the turn stable between adjacent rows of pickups.
    utility = RISK_APPETITE*(1.6*np.log1p(income) + 1.35*output) - costs - .2*(1.-DIR @ DIR[int(original)])
    best = int(np.where(safe, utility, -np.inf).argmax())
    if income[best] > income[original]+.32 and utility[best] > utility[original]+.24:
        return best, "farm_strike" if output[best] > output[original]+.20 else "farm"
    return None

