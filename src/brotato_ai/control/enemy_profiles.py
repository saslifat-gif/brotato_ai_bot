"""Identity priors from bridge observations. Do not infer a dash from a name alone."""
from collections.abc import Mapping
from dataclasses import replace
from math import hypot, isfinite
from brotato_ai.domain.actions import ACTION_VECTORS

# id -> (method, median body radius, median speed, dash speed, windup ms, sample count)
# Counts refer to distinct observed direction changes followed by aligned dashes.
PROFILES = {
    "baby_alien": ("contact", 16, 249, 0, 0, 0),
    "helmet_alien": ("contact", 21, 253, 0, 0, 0),
    "chaser": ("contact", 16, 380, 0, 0, 0),
    "looter": ("contact", 21, 353, 0, 0, 0),
    "bruiser": ("charge", 27, 300, 1000, 435, 36),
    "charger": ("charge", 25, 400, 900, 467, 5),
}


def vec(v):
    if not isinstance(v, Mapping):
        return (0., 0.)
    try:
        x, y = float(v['x']), float(v['y'])
        if isfinite(x) and isfinite(y):
            return x, y
    except (KeyError, TypeError, ValueError):
        pass
    return (0., 0.)


def committed_dash(enemy):
    """Recognize a measured dash even when the attack node has no active flag.

    A charger walking at ordinary speed still has is_charging. Conversely,
    313 samples above 575 px/s in a Scissors game all lacked is_attacking.
    Require the charge type plus observed speed in the dash range.
    """
    if not enemy.get("is_charging"):
        return False
    speed = hypot(*vec(enemy.get("velocity")))
    if enemy.get("is_attacking"):
        return speed >= 490
    if enemy.get("id") == "croc" and (enemy.get("is_boss") or enemy.get("is_elite")):
        # The native elite crossed the arena at 1,350 px/s with the
        # charging flag set, but the attack flag stayed false throughout.
        return speed >= 850
    return (enemy.get("id") in {"charger", "bruiser", "horned_charger", "horned_bruiser"}
            and speed >= 650)


class EnemyForecast:
    def __init__(self):
        self.context = None
        self.last = {}
        self.active = []
        self.blocked = set()

    def apply(self, snapshot, risks):
        now = snapshot.timestamp_ms
        context = (snapshot.session, snapshot.wave_number)
        old = self.last if self.context == context else {}
        self.last = {}
        self.active = []
        self.blocked.clear()
        self.context = context
        if snapshot.phase != 'combat' or now < 0:
            return risks
        state = snapshot.payload
        player = state['player']
        px, py = vec(player.get('position'))
        speed = max(150, float((state.get('combat') or {}).get('move_speed') or 300))
        radius = max(18, float(player.get('radius') or 28))
        extra = [0.] * 9
        for e in state.get('enemies') or ():
            if not isinstance(e, Mapping) or e.get('dead') or e.get('is_boss') or e.get('is_elite'):
                continue
            name = str(e.get('id','')).lower()
            profile = PROFILES.get(name)
            if not profile or not e.get('position'):
                continue
            method, body, typical, dash, delay, count = profile
            body = max(body, float(e.get('radius') or body))
            x, y = vec(e['position'])
            rx, ry = x-px, y-py
            vx, vy = vec(e.get('velocity'))
            if method == 'contact':
                # Small extra separation from approaching fast pursuers.
                if hypot(rx, ry) > 450 or rx*vx+ry*vy >= 0:
                    continue
                margin = body + radius + .22 * typical
                for a,(mx,my) in ACTION_VECTORS.items():
                    gap = hypot(rx+.3*(vx-mx*speed), ry+.3*(vy-my*speed))
                    extra[int(a)] += .35 * max(0., 1-gap/margin)**2
                continue
            uid = e.get('runtime_id')
            if uid in (None, '') or e.get('attack_method') not in (None,'','charge','unknown'):
                continue
            key = (name,uid)
            direction = vec(e.get('charge_direction'))
            prev = old.get(key)
            start = None
            if prev and 0 <= now-prev[0] <= 160 and hypot(*direction)>0 and hypot(vx,vy)<.75*dash:
                changed = hypot(direction[0]-prev[1][0],direction[1]-prev[1][1]) > .01
                start = now if changed else prev[2]
            self.last[key] = (now,direction,start)
            if start is None or now-start > delay+90:
                continue
            lead = max(0., (delay-(now-start))/1000.)
            length = hypot(*direction)
            dx, dy = (v*dash/length for v in direction)
            reach = body + radius + 36
            worst = 0.
            for a,(mx,my) in ACTION_VECTORS.items():
                # Project player motion through windup, then check a short dash segment.
                ax, ay = mx*speed, my*speed
                bx, by = rx-lead*ax, ry-lead*ay
                ux, uy = dx-ax, dy-ay
                t = min(.48, max(0., -(bx*ux+by*uy)/max(1.,ux*ux+uy*uy)))
                gap = hypot(bx+t*ux, by+t*uy)
                penalty = (3. if count >= 10 else 2.) * max(0.,1-gap/reach)**2
                if penalty > .01:
                    self.blocked.add(int(a))
                extra[int(a)] += penalty
                worst = max(worst, penalty)
            if worst > .05:
                self.active.append((name, uid, round(1000*lead)))
        if not any(extra):
            return risks
        return {a: replace(r, enemy=r.enemy + min(4.,extra[int(a)])) for a,r in risks.items()}
