"""Conservative first-hit approximation for visible direct-fire weapons."""
from math import hypot
from statistics import median
from brotato_ai.domain.bull import shop_hit
from .motion import xy

# Only model known ranged attacks. One projectile, no crits, procs or bounces.
SPEED = {"weapon_smg":3000., "weapon_slingshot":2000., "weapon_double_barrel_shotgun":2500.}
# Near-term predicted kills were unreliable in the development recordings.
# A provisional kill stops targeting but remains a geometric hazard for 250 ms.
SAFETY_MARGIN = .25


class Fire:
    def __init__(self, state, stats=None, campaign=None):
        self.campaign = campaign
        character = state["combat"].get("character_id")
        self.stationary = character == "character_soldier"
        self.burst = shop_hit(stats or {}) if character == "character_bull" else 0
        self.next_burst = 0.
        self.guns = [g for g in state["combat"].get("weapons", ())
                     if g.get("id") in SPEED and g.get("damage",0)>0 and g.get("range",0)>0]
        self.flying = []
        self.pending = []
        self.provisional = {}
        self.spent = set()
        self.eliminated = 0
        for g in self.guns:
            g["cooldown_seconds"] = max(0.,g.get("cooldown_seconds",g.get("cooldown_remaining",0)/60))
        if not self.guns:
            return
        # Existing projectiles have no weapon link. Use the median damage for a
        # homogeneous loadout only and require a direct centerline intersection.
        ids = {g["id"] for g in self.guns}
        if len(ids) == 1:
            damage = median(g["damage"] for g in self.guns)
            expected = SPEED[self.guns[0]["id"]]
            for p in state["projectiles"]:
                if p.get("hostile",True) or abs(hypot(*xy(p,"velocity"))-expected)>1:
                    continue
                if "bullet" in p.get("id",""):
                    self.flying.append((p,damage))

    @staticmethod
    def impact(shot,targets,dt):
        px,py = xy(shot)
        vx,vy = xy(shot,"velocity")
        speed = hypot(vx,vy)
        best = speed*dt
        target = None
        for o in targets:
            if o.get("dead"):
                continue
            x,y = xy(o)
            dx,dy = x-px,y-py
            along = (dx*vx+dy*vy)/speed
            radius = o["radius"]+6
            if (along >= 0 and along-radius <= best
                    and abs(dx*vy-dy*vx) < radius*speed):
                best = max(0,along-radius)
                target = o
        return target

    def apply(self, target, damage, now):
        if target.get("dead") or "health" not in target or id(target) in self.provisional:
            return
        if self.campaign is not None:
            self.campaign.inflict(target,damage,now)
        elif target["health"] <= damage:
            self.provisional[id(target)] = (target,now if self.burst else now+SAFETY_MARGIN)
        else:
            target["health"] -= damage

    def on_contact(self,state,now):
        if not self.burst or now < self.next_burst:
            return
        self.next_burst = now+.5
        x,y = xy(state["player"])
        for o in state["enemies"]:
            if not o.get("dead") and hypot(x-o["position"]["x"],y-o["position"]["y"]) < 220+o["radius"]:
                self.pending.append((now+.067,o,self.burst))

    def advance(self,state,now,dt,moving):
        if not (self.guns or self.pending or self.provisional):
            return
        targets = state["enemies"]
        for key,(target,until) in list(self.provisional.items()):
            if now >= until:
                target["health"] = 0
                target["dead"] = True
                self.eliminated += 1
                del self.provisional[key]
        if self.pending:
            later = []
            for at,target,damage in self.pending:
                if at <= now:
                    self.apply(target,damage,now)
                else:
                    later.append((at,target,damage))
            self.pending = later
        if self.flying:
            flying = []
            for shot,damage in self.flying:
                target = self.impact(shot,targets,dt)
                if target is not None:
                    self.apply(target,damage,now)
                    self.spent.add(id(shot))
                else:
                    flying.append((shot,damage))
            self.flying = flying
        closest = None
        x,y = xy(state["player"])
        for gun in self.guns:
            cd = max(0.,gun["cooldown_seconds"]-dt)
            if cd==0 and not gun.get("is_reloading") and not (moving and self.stationary):
                if closest is None:
                    closest = min(((hypot(x-o["position"]["x"], y-o["position"]["y"]),i)
                                   for i,o in enumerate(targets) if not o.get("dead")
                                   and id(o) not in self.provisional),
                                  default=(float("inf"),-1))
                distance,index = closest
                if distance <= gun["range"]:
                    travel = distance/SPEED[gun["id"]]
                    pellets = min(2,gun.get("projectiles",1)) if distance<150 else 1
                    damage = gun["damage"]*pellets
                    if self.campaign is not None:
                        self.campaign.shoot(gun,targets[index],now+travel,damage)
                    else:
                        self.pending.append((now+travel,targets[index],damage))
                    cd = (max(1,gun.get("cooldown_frames",gun.get("cooldown_duration",1)))+1)/60
            gun["cooldown_seconds"] = cd
            gun["cooldown_remaining"] = cd*60
            gun["ready"] = cd<=0 and not gun.get("is_reloading")
