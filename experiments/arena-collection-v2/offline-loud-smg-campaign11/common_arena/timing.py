"""Estimate the 60 Hz movement clock using only observations at or before reset."""
from math import dist, exp, floor, hypot
from .motion import ACTION_VECTORS, speed, xy
from .records import elapsed

HZ = 60
PHASES = tuple((i+.5)/32 for i in range(32))


def recent(past, current):
    prefix = []
    after = current
    for before in reversed(past):
        if (before["wave"]["number"] != after["wave"]["number"]
                or not 0 < elapsed(before, after) <= .16):
            break
        prefix.append(before)
        after = before
        if len(prefix) == 16:
            break
    return list(reversed(prefix))


def physics_count(previous, a, b):
    """Infer an integer count from earlier straight tracks or a resolved input turn."""
    duration = elapsed(a,b)*HZ
    if a["projectiles"] and b["projectiles"]:
        seen = {p.get("runtime_id"):p for p in b["projectiles"]}
        for o in a["projectiles"]:
            end = seen.get(o.get("runtime_id"))
            v = xy(o,"velocity")
            if not end or hypot(*v) < 100 or dist(v,xy(end,"velocity")) > .1:
                continue
            x,y = xy(o)
            n = round(dist(xy(o),xy(end))*HZ/hypot(*v))
            if (abs(n-duration) < 1.2 and
                    dist((x+v[0]*n/HZ, y+v[1]*n/HZ),xy(end)) < .05):
                return n
    # A straight, constant-speed enemy gives the same clock even while idle.
    if a["enemies"]:
        seen = {o.get("runtime_id"):o for o in b["enemies"]}
        for o in a["enemies"]:
            end = seen.get(o.get("runtime_id"))
            v = xy(o,"velocity")
            if not end or hypot(*v)<140 or dist(v,xy(end,"velocity"))>8:
                continue
            steps = dist(xy(o),xy(end))*HZ/hypot(*v)
            n = round(steps)
            if n>0 and abs(steps-n)<.002 and abs(n-duration)<1.2:
                return n
    if previous is None or "applied" not in previous or "applied" not in a:
        return None
    ux,uy = ACTION_VECTORS[previous["applied"]]
    vx,vy = ACTION_VECTORS[a["applied"]]
    dx,dy = [(q-p)*HZ/max(1,speed(a)) for p,q in zip(xy(a["player"]),xy(b["player"]))]
    if hypot(dx,dy) < .1:
        return None
    choices = []
    for k in range(max(1,int(duration)-1), int(duration)+3):
        error = min(hypot(dx-(k-n)*ux-n*vx, dy-(k-n)*uy-n*vy) for n in range(k+1))
        choices.append((error,k))
    (error,k),(second,_) = sorted(choices)[:2]
    if error < .15 and second > .25 and abs(k-duration) < 1.3:
        return k
    return None


class Clock:
    def __init__(self, past, current):
        history = [*past, current]
        # An isolated long interval usually contains an extra movement step.
        # When the entire control loop is slow, more of it belongs to old input.
        self.cadence = elapsed(history[0],current)*HZ/len(past) if past else 4.
        losses = [0.] * len(PHASES)
        count = 0
        for i in range(len(past)-1, -1, -1):
            a,b = history[i:i+2]
            n = physics_count(history[i-1] if i else None, a,b)
            if n is None:
                continue
            ta,tb = a["wave"]["time_left"]*HZ, b["wave"]["time_left"]*HZ
            for j,z in enumerate(PHASES):
                losses[j] += .75**count * abs(floor(ta+z)-floor(tb+z)-n)
            count += 1
        self.phase = None
        if count:
            best = min(losses)
            weights = [exp(-3*(v-best)) for v in losses]
            # Use one weighted median phase throughout. Rounding individual
            # intervals independently would accumulate extra or missing ticks.
            half = sum(weights)/2
            for z,w in zip(PHASES,weights):
                half -= w
                if half <= 0:
                    self.phase = z
                    break
        self.t = current["wave"]["time_left"]*HZ

    def advance(self, interval):
        before = self.t
        self.t -= interval*HZ
        if self.phase is None:
            return interval
        return (floor(before+self.phase)-floor(self.t+self.phase))/HZ


    def delay(self, interval, motion_time):
        ticks = interval*HZ
        extra = ticks>=6.25 or (ticks>=3.75 and self.cadence<4.)
        self.cadence += .125*(ticks-self.cadence)
        return max(0., motion_time - (2 if extra else 1)/HZ)
