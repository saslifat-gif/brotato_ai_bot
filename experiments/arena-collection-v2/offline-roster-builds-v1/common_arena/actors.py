"""Kinematic estimates for the visible roster. Units use arena coordinates and seconds."""
from math import dist, hypot
from statistics import median
from brotato_ai.control.enemy_profiles import committed_dash
from .motion import clamp, xy
from .records import elapsed

# Measured walking and rush speeds, approximate lock distance.
CHARGES = {"charger": (400,900,300), "horned_charger": (425,925,300),
           "bruiser": (300,1000,500), "horned_bruiser": (300,1000,500)}
PURSUIT = {"chaser","baby_alien","helmet_alien","pursuer","fin_alien"}
# Typical center spacing of adjacent pairs / 2. Damage radii remain unchanged.
BODY = {"baby_alien":21.9,"helmet_alien":21.9,"charger":24.2,"horned_charger":24.2,
        "chaser":19.,"fin_alien":19.,"pursuer":14.,"spitter":14.,"junkie":14.,
        "bruiser":16.,"horned_bruiser":16.,"buffer":8.5,"fly":7.}


def separate(actors, moves, dt):
    """Project crowded pairs apart using a local grid. A rush pushes past walkers."""
    cells = {}
    amount = min(1.,60*dt)
    for i,actor in enumerate(actors):
        if actor.o.get("dead"):
            continue
        x,y = moves[i][:2]
        a,b = int(x//50),int(y//50)
        for u in (a-1,a,a+1):
            for v in (b-1,b,b+1):
                for j in cells.get((u,v),()):
                    other = actors[j]
                    dx,dy = x-moves[j][0],y-moves[j][1]
                    r = actor.body+other.body
                    d2 = dx*dx+dy*dy
                    if d2 >= r*r or d2 == 0:
                        continue
                    d = d2**.5
                    push = amount*min(r-d,7.)/d
                    w = other.mass/(actor.mass+other.mass)
                    x += dx*push*w
                    y += dy*push*w
                    moves[j][0] -= dx*push*(1-w)
                    moves[j][1] -= dy*push*(1-w)
        moves[i][0],moves[i][1] = x,y
        cells.setdefault((a,b),[]).append(i)


def trails(history, frame):
    result = {}
    for h in history:
        age = elapsed(h,frame)
        for o in h["enemies"]:
            if o.get("runtime_id") is not None:
                result.setdefault(o["runtime_id"],[]).append((age,o))
    return result


def norm(o):
    return hypot(*xy(o,"velocity"))


def aim(o):
    return xy(o,"charge_direction") if o.get("charge_direction") else (0.,0.)


def unit(x,y):
    r = hypot(x,y) or 1.
    return x/r,y/r


class Actor:
    def __init__(self, o, history, arena):
        self.o = o
        self.arena = arena
        self.name = o.get("id")
        self.body = BODY.get(self.name,min(20.,o.get("radius",15.)))
        self.mass = 1.
        self.follow = ("follow_target" in o.get("movement_type","")
                       and not (o.get("is_boss") or o.get("is_elite")))
        self.dash = committed_dash(o)
        self.launch = None
        self.stop = None
        self.cooldown = False
        self.walk = norm(o)
        self.ramp = 0.
        if self.name in CHARGES:
            self.charge(history)
        elif self.name in PURSUIT and self.follow:
            self.recover(history)

    def recover(self, history):
        # Linear velocity includes transient knocks and crowd pushes.
        v = self.walk
        recent = [norm(p) for t,p in history[-6:] if t<.44]
        nominal = {"chaser":380, "fin_alien":400, "pursuer":420}.get(self.name,250)
        typical = median([s for s in recent+[v] if 130<s<680] or [nominal])
        if self.name=="pursuer" and v<160 and recent and max(recent)>250:
            self.ramp = 300.
        elif v>typical*1.12 or v<.88*typical or v>680:
            self.walk = typical
        if self.name in {"helmet_alien", "baby_alien"} and self.walk>470:
            self.walk = nominal

    def charge(self,history):
        o = self.o
        walk,rush,self.range = CHARGES[self.name]
        self.rush = rush
        self.direction = unit(*aim(o))
        age = 0.
        first = o
        changed = None
        prior_dash = False
        for t,p in reversed(history):
            if dist(aim(p),aim(o)) >= 1:
                changed = t-age
                break
            if norm(p)>640:
                prior_dash = True
            first,age = p,t
        u,v = xy(o,"velocity")
        aligned = u*self.direction[0]+v*self.direction[1]
        speed = hypot(u,v)
        if self.dash or (prior_dash and aligned > 440):
            self.dash = True
            if aligned < .8*speed:
                self.direction = unit(u,v)
            self.rush = speed
            duration = 0.
            onset = False
            for t,p in reversed(history):
                if norm(p)<480:
                    duration = min(t,dist(xy(o),xy(p))/rush)
                    onset = True
                    break
                duration = t
            # If the entire track was a dash, its age is a lower bound.
            self.stop = max(.01,.75-duration)*(1. if onset else .5)
        elif prior_dash:
            self.cooldown = True
        elif hypot(*aim(o))>=1 and ((changed is not None and age<.44) or speed<115):
            # A newly committed aim can arrive one turn before velocity reads zero.
            if changed is not None:
                remaining = (.43-.44*changed if norm(first)>130 else .42-.76*changed)-age
            else:
                remaining = .5*max(0,.42-age)
            self.launch = max(0,remaining+.006)
            self.stop = self.launch+.74
        self.walk = walk if speed<.85*walk or speed>1.15*walk else speed

    def move(self, x, y, time, h):
        o = self.o
        a,b = xy(o)
        u,v = xy(o,"velocity")
        dx,dy = x-a,y-b
        r = hypot(dx,dy)
        dash = self.dash
        if self.name in CHARGES:
            if self.stop is not None and time>=self.stop:
                self.stop = self.launch = None
                self.dash = dash = False
                self.cooldown = True
                u,v = (0.,0.)
            if (self.stop is None and not self.cooldown
                    and self.range-28 < r <= self.range and dx*u+dy*v>0
                    and ("charger" in self.name or not hypot(*aim(o)))):
                self.direction = unit(dx,dy)
                self.launch = time+.42
                self.stop = self.launch+.74
            if self.stop is not None:
                dash = self.launch is None or time+h>=self.launch
                d = max(0.,min(time+h,self.stop)-max(time,self.launch or 0.))
                u,v = (s*self.rush*d/h for s in self.direction)
            elif self.follow and r:
                u,v = dx*self.walk/r,dy*self.walk/r
        elif self.follow and not dash and not o.get("is_attacking") and r:
            if self.name in PURSUIT or (self.walk < 650 and dx*u+dy*v > .45*r*self.walk):
                speed = self.walk + self.ramp*time
                u,v = dx*speed/r,dy*speed/r
        tx,ty = a+u*h,b+v*h
        if dash:
            tx = clamp(tx,(0,self.arena["width"]))
            ty = clamp(ty,(0,self.arena["height"]))
        self.mass = 5. if dash or self.stop is not None else 1.
        return [tx,ty,u,v]
