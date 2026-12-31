"""Counterfactual movement from a single visible state, with no future replay."""
from copy import deepcopy
from math import hypot, cos, sin
from brotato_ai.control.enemy_profiles import committed_dash
from .motion import ACTION_VECTORS, STEP, path, xy, clamp, speed
from .actors import Actor, trails, separate
from .timing import Clock, HZ, recent
from .fire import Fire
from .records import Scenario, snapshot

COMMAND_SECONDS = .032
HORIZON = 1.0


def vector(x, y):
    return {"x": x, "y": y}


def distance(x, y, dx, dy):
    """Swept center distance over one motion segment."""
    norm = dx*dx + dy*dy
    t = clamp(-(x*dx + y*dy)/norm, (0, 1)) if norm else 0
    return hypot(x+t*dx, y+t*dy)


def velocity(o, x, y):
    u, v = xy(o, "velocity")
    if (o.get("is_boss") or o.get("is_elite") or committed_dash(o)
            or o.get("is_attacking") or "follow_target" not in o.get("movement_type", "")):
        return u, v
    ox, oy = xy(o)
    dx, dy = x-ox, y-oy
    d = hypot(dx, dy)
    speed = hypot(u, v)
    # Do not convert a wind-up, knockback or sideways run into a pursuit.
    if not (0 < speed < 650 and dx*u + dy*v > .45*d*speed):
        return u, v
    return dx*speed/d, dy*speed/d


def warning_gap(o, x, y, nx, ny, dt, radius):
    """Clip to the active interval. Interpolate moving slash boxes in local axes."""
    delay = o["time_to_activate"]
    end = delay + o["duration"]
    u, v = xy(o, "velocity")
    cx, cy = xy(o)
    frames = o.get("slash_frames") or []
    gap = float("inf")
    start, stop = max(0., delay), min(end, dt)
    if start <= stop:
        dx, dy = (nx-x)/dt-u, (ny-y)/dt-v
        if o.get("shape") == "circle":
            gap = distance(x-cx+dx*start, y-cy+dy*start,
                           dx*(stop-start), dy*(stop-start)) - o["radius"] - radius
        else:
            c, s = cos(o.get("rotation", 0)), sin(o.get("rotation", 0))
            poses = frames or [(delay, cx, cy, o["width"]/2, o["height"]/2),
                               (end, cx, cy, o["width"]/2, o["height"]/2)]
            for a, b in zip(poses, poses[1:]):
                lo, hi = max(a[0], start), min(b[0], stop)
                if lo > hi or b[0] <= a[0]:
                    continue
                for t in (lo, (lo+hi)/2, hi):
                    ratio = (t-a[0])/(b[0]-a[0])
                    ox, oy, w, h = (i+(j-i)*ratio for i,j in zip(a[1:], b[1:]))
                    rx, ry = x+dx*t-ox, y+dy*t-oy
                    gap = min(gap, hypot(max(0, abs(c*rx+s*ry)-w),
                                         max(0, abs(c*ry-s*rx)-h))-radius)
    o["position"] = vector(cx+u*dt, cy+v*dt)
    if frames:
        o["slash_frames"] = [[t-dt, a+u*dt, b+v*dt, w, h] for t,a,b,w,h in frames]
    o["time_to_activate"] -= dt
    o["active"] = delay <= dt < end
    return gap


def pieces(segments):
    """Resolve pursuit at physics frequency, keeping wall and input breakpoints."""
    for h,x,y,nx,ny,u,v in segments:
        t = 0.
        while t < h-1e-10:
            end = min(t+1/HZ,h)
            yield (end-t,x+(nx-x)*t/h,y+(ny-y)*t/h,
                   x+(nx-x)*end/h,y+(ny-y)*end/h,u,v)
            t = end


class World:
    """Contacts measure geometric exposure. Use a causal prefix if one is available."""
    def __init__(self, frame, baseline=False, *, past=(), legacy=False, horizon=HORIZON, stats=None,
                 campaign=None):
        if not 0 < horizon <= HORIZON:
            raise ValueError("Horizon must lie in (0, 1] seconds")
        if isinstance(frame, Scenario):
            past,frame,stats = frame.past,frame.state,frame.stats
        self.campaign = campaign
        self.horizon = frame["wave"]["time_left"] if campaign is not None else horizon
        self.state = deepcopy(snapshot(frame))
        self.baseline = baseline
        self.legacy = legacy or baseline
        self.steps = 0
        self.elapsed = 0.
        self.physical = 0.
        self.done = False
        if not self.legacy:
            self.fire = Fire(self.state,stats,campaign)
            past = recent(past,frame)
            self.clock = Clock(past,frame)
            tracks = trails(past,frame)
            self.actors = [Actor(o,tracks.get(o.get("runtime_id"),()),self.state["arena"])
                           for o in self.state["enemies"]]
            self.prior = past[-1].get("applied") if past else None
        for o in self.state["attack_indicators"]:
            if o.get("active"):
                o["time_to_activate"] = min(0, o.get("time_to_activate", 0))
            o.setdefault("velocity", vector(0., 0.))
            o.setdefault("duration", .12)

    def advance(self, action, interval=STEP):
        if self.done:
            raise RuntimeError("Reset after a terminal or truncated episode")
        s = self.state
        p = s["player"]
        radius = p["radius"]
        gap = float("inf")
        cause = None
        pickups = 0
        if action not in ACTION_VECTORS or not 0 < interval <= .16:
            raise ValueError("Expected movement index 0–8 and interval in (0, .16]")
        dt = min(interval, s["wave"]["time_left"], self.horizon - self.elapsed)
        if dt <= 0:
            raise ValueError("Cannot start beyond wave end")
        if self.legacy:
            lag = 0 if self.baseline else max(0., interval - COMMAND_SECONDS)
            segments = path(s,action,lag,dt)
        else:
            if self.steps == 0 and self.prior is not None:
                step_speed = speed(s)
                p["velocity"] = vector(*(d*step_speed for d in ACTION_VECTORS[self.prior]))
            motion_time = self.clock.advance(dt)
            lag = self.clock.delay(interval,motion_time+interval-dt)
            segments = pieces(path(s,action,lag,motion_time))
        for h,x,y,nx,ny,vx,vy in segments:
            contact = False
            if not self.legacy:
                self.fire.advance(s,self.physical,h,bool(vx or vy))
                # Pursuit reacts one physics frame behind the current input.
                dx,dy = xy(p,"velocity")
                px,py = x-dx/HZ,y-dy/HZ
                moves = [actor.move(px,py,self.physical,h) for actor in self.actors]
                separate(self.actors,moves,h)
            for kind in ("enemies", "projectiles", "pickups"):
                for index,o in enumerate(s[kind]):
                    a, b = xy(o)
                    if kind == "enemies" and not self.legacy:
                        tx,ty,u,v = moves[index]
                    else:
                        u, v = (velocity(o,x,y) if kind=="enemies" and not self.baseline
                                else xy(o, "velocity"))
                        tx, ty = a+u*h, b+v*h
                        if kind == "enemies" and committed_dash(o):
                            tx = clamp(tx, (0, s["arena"]["width"]))
                            ty = clamp(ty, (0, s["arena"]["height"]))
                    o["position"] = vector(tx, ty)
                    o["velocity"] = vector(u, v)
                    if o.get("dead") or not o.get("hostile", True) or not o.get("size_known"):
                        continue
                    if kind == "projectiles" and o.get("id") == "res://projectiles/explosion.tscn":
                        continue
                    d = distance(a-x,b-y,tx-a-nx+x,ty-b-ny+y) - radius - o["radius"]
                    if kind == "pickups":
                        if d <= 0:
                            pickups += int(o.get("category") == "material")
                            if self.campaign is not None:
                                self.campaign.collect(o)
                            o["taken"] = True
                    elif o["shape"] == "circle":
                        contact |= d <= 0
                        if d <= 0 and self.campaign is not None:
                            self.campaign.touch(o,self.physical)
                        if d < gap:
                            gap, cause = d, kind
            s["pickups"] = [o for o in s["pickups"] if not o.get("taken")]
            for o in s["attack_indicators"]:
                d = warning_gap(o, x, y, nx, ny, h, radius)
                contact |= d <= 0
                if d < gap:
                    gap, cause = d, "warning"
            s["attack_indicators"] = [o for o in s["attack_indicators"]
                                      if o["time_to_activate"] + o["duration"] > 0]
            p["position"], p["velocity"] = vector(nx, ny), vector(vx, vy)
            self.physical += h
            if self.campaign is not None and p["health"] <= 0:
                break
            if contact and not self.legacy and self.campaign is None:
                self.fire.on_contact(s,self.physical)
        s["wave"]["time_left"] -= dt
        self.steps += 1
        self.elapsed += dt
        self.done = self.elapsed >= self.horizon - 1e-8 or s["wave"]["time_left"] <= 1e-8
        return {"contact": cause if gap <= 0 else None, "gap": gap, "materials_touched": pickups}

    def observation(self):
        """Projected casualties still have motion traces in the position audit."""
        if self.legacy or not (self.fire.eliminated or self.fire.spent):
            return self.state
        return dict(self.state,enemies=[o for o in self.state["enemies"] if not o.get("dead")],
                    projectiles=[o for o in self.state["projectiles"] if id(o) not in self.fire.spent])
