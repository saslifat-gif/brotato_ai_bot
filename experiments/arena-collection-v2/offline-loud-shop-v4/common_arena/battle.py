"""Full-wave extension of World. Everything after spawn is simulated."""
from collections import deque
from math import cos, sin, tau, hypot, floor
from random import Random
from .actors import Actor,CHARGES,unit
from .encounters import reference,schedule
from .motion import STEP,xy,clamp
from .world import World,vector


def circle(x,y,radius,u=0.,v=0.,**kw):
    return dict(position=vector(x,y),velocity=vector(u,v),radius=radius,shape="circle",
                width=2*radius,height=2*radius,size_known=True,**kw)


class Battle:
    def __init__(self,build,wave,seed):
        self.build = build
        self.wave = wave
        self.level = build.level
        self.stats = s = build.effective()
        plan = reference(build.danger)[wave]
        arena = plan["arena"].copy()
        self.spawns = deque(schedule(plan,seed,wave,s["number_of_enemies"]))
        self.rng = Random(f"{seed}/damage/{wave}")
        self.drops = Random(f"{seed}/drop/{wave}")
        self.serial = 0
        self.bosses = sum(c["is_boss"] for _,c,_,_ in self.spawns)
        self.boss_kills = self.kills = self.damage = self.income = self.crates = 0
        self.immune = self.siphon = self.regen = 0.
        self.ticks = 0
        self.outcome = None
        self.start_cash = build.cash
        guns = build.guns()
        hp = s["max_hp"]
        start = max(1,min(hp,round(hp*(1+build.stats.pop("hp_start_next_wave",0)/100))))
        self.start_hp = start
        state = dict(phase="combat",arena=arena,
            wave=dict(number=wave,duration=plan["duration"],time_left=plan["duration"],is_horde=plan["horde"]),
            player=circle(arena["width"]/2,arena["height"]/2,21,health=start,max_health=hp),
            enemies=[],projectiles=[],pickups=[],attack_indicators=[],
            counters=dict(kills=0,materials=build.cash),
            combat=dict(character_id=build.character,armor=s["armor"],dodge=s["dodge"]/100,
                attack_speed=s["attack_speed"],move_speed=max(140,floor(450+4.5*s["speed"])),
                weapons=guns,weapon_count=len(guns),ranged_count=len(guns),melee_count=0,
                weapon_range=max((g["range"] for g in guns),default=170)))
        self.world = World(state,stats=s,campaign=self)
        self.state = self.world.state
        self.player = self.state["player"]
        self.opening = dict(hp=start,max_hp=hp,armor=s["armor"],speed=state["combat"]["move_speed"],
                            weapons=list(build.weapons),damage=[g["damage"] for g in guns],
                            periods=[g["cooldown_frames"] for g in guns],cash=build.cash)

    def uid(self):
        self.serial += 1
        return str(self.serial)

    def spawn(self,spec,angle,distance):
        a = self.state["arena"]
        px,py = xy(self.player)
        x = clamp(px+(620+distance*470)*cos(tau*angle),(16,a["width"]-16))
        y = clamp(py+(620+distance*470)*sin(tau*angle),(16,a["height"]-16))
        if hypot(x-px,y-py)<350:
            x,y = a["width"]-x,a["height"]-y
        dx,dy = unit(px-x,py-y)
        name,sp = spec["id"],spec["speed"]
        major = spec["is_boss"] or spec["is_elite"]
        if name in CHARGES:
            sp = CHARGES[name][0]
        o = circle(x,y,spec["radius"],dx*sp,dy*sp,id=name,runtime_id=self.uid(),
                   health=spec["max_health"],max_health=spec["max_health"],
                   contact_damage=spec["contact_damage"],is_charging=name in CHARGES,
                   is_boss=spec["is_boss"],is_elite=spec["is_elite"],
                   movement_type="follow_target",charge_direction=vector(0,0))
        self.state["enemies"].append(o)
        actor = Actor(o,(),a)
        actor.follow = True
        actor.shoots = major or name in ("spitter","junkie")
        actor.next_shot = self.world.elapsed+.6+distance
        self.world.actors.append(actor)

    def shots(self):
        x,y = xy(self.player)
        t = self.world.elapsed
        for actor in self.world.actors:
            if not actor.shoots or actor.next_shot > t:
                continue
            o = actor.o
            a,b = xy(o)
            dx,dy = unit(x-a,y-b)
            boss = o["is_boss"] or o["is_elite"]
            actor.next_shot = t+(1.3 if boss else 2.2)
            for angle in ((-.25,0,.25) if boss else (0,)):
                u,v = dx*cos(angle)-dy*sin(angle),dy*cos(angle)+dx*sin(angle)
                self.state["projectiles"].append(circle(a,b,17,450*u,450*v,
                    id="enemy_shot",hostile=True,runtime_id=self.uid(),
                    damage=o["contact_damage"],expires=t+4))

    def shoot(self,gun,target,when,damage):
        if self.rng.random()<gun["crit_chance"]:
            damage *= gun["crit_damage"]
        self.world.fire.pending.append((when,target,damage))
        if gun["id"]=="weapon_slingshot":
            visited = {target["runtime_id"]}
            for _ in range(1+gun["tier"]):
                x,y = xy(target)
                d,index = min(((hypot(x-o["position"]["x"],y-o["position"]["y"]),i)
                                  for i,o in enumerate(self.state["enemies"])
                                  if not o.get("dead") and o["runtime_id"] not in visited),
                                 default=(1000,-1))
                if d>350:
                    break
                target = self.state["enemies"][index]
                visited.add(target["runtime_id"])
                damage = max(1,damage*.85)
                when += d/2000
                self.world.fire.pending.append((when,target,damage))

    def inflict(self,o,damage,now):
        if o.get("dead"):
            return
        o["health"] = max(0,o["health"]-damage)
        if now>=self.siphon and self.rng.random()<self.stats["lifesteal"]/100:
            self.heal(1)
            self.siphon = now+.1
        if o["health"]>0:
            return
        o["dead"] = True
        self.kills += 1
        self.boss_kills += int(o["is_boss"])
        self.state["counters"]["kills"] = self.kills
        if o["is_elite"] or o["is_boss"] or self.drops.random()<min(.05,.002*(1+max(0,self.stats["luck"])/100)):
            self.crates += 1
        if self.drops.random() < max(.35,1-.035*(self.wave-1)):
            value = 1+int(self.build.bank>0)
            self.build.bank -= value-1
            self.state["pickups"].append(circle(*xy(o),16,id="material",kind="material",
                                                category="material",material_value=value))

    def collect(self,o):
        if self.player["health"]<=0:
            return
        value = o["material_value"]
        self.income += value
        self.build.cash += value
        self.state["counters"]["materials"] = self.build.cash
        before = self.build.level
        self.build.experience(value)
        if self.build.level!=before:
            self.player["max_health"] = self.build.effective()["max_hp"]
            self.heal(self.build.level-before)

    def heal(self,amount):
        if self.stats['torture']:
            return
        self.player["health"] = min(self.player["max_health"],self.player["health"]+amount)

    def touch(self,o,now):
        if o.get("hostile") and "expires" in o:
            o["dead"] = True
        if now<self.immune or self.player["health"]<=0:
            return
        self.immune = now+.45
        if self.rng.random()<min(.6,self.stats["dodge"]/100):
            return
        armor = self.stats["armor"]
        gross = o.get("contact_damage",o.get("damage",1))
        net = gross*(1-armor/(15+abs(armor)))
        lost = min(self.player["health"],max(1,floor(net+self.rng.random())))
        self.damage += lost
        self.player["health"] -= lost
        self.world.fire.on_contact(self.state,now)

    def advance(self,action):
        if self.outcome:
            raise RuntimeError("Wave has ended")
        t = self.world.elapsed
        while self.spawns and self.spawns[0][0] <= t:
            self.spawn(*self.spawns.popleft()[1:])
        self.shots()
        x,y = xy(self.player)
        for o in self.state["pickups"]:
            a,b = xy(o)
            if hypot(a-x,b-y) <= max(37,120*(1+self.stats["pickup_range"]/100)):
                o["velocity"] = vector(*(v*950 for v in unit(x-a,y-b)))
            else:
                o["velocity"] = vector(0,0)
        self.world.advance(action,STEP)
        self.world.actors = [a for a in self.world.actors if not a.o.get("dead")]
        self.state["enemies"] = [a.o for a in self.world.actors]
        self.state["projectiles"] = [o for o in self.state["projectiles"] if not o.get("dead") and o["expires"]>t]
        if self.player["health"]<=0:
            self.outcome = "death"
        else:
            self.ticks += 1
            if self.ticks % 24 == 0:
                lost = min(self.stats['lose_hp_per_second'], self.player['health']-1)
                self.damage += lost
                self.player['health'] = min(self.player['max_health'], self.player['health']-lost+self.stats['torture'])
            if not self.stats['torture'] and self.stats["hp_regeneration"]>0:
                self.regen += STEP*(self.stats["hp_regeneration"]+1.25)/11.25
                self.heal(int(self.regen))
                self.regen %= 1
            if self.wave==20 and self.bosses and self.boss_kills>=self.bosses:
                self.outcome = "boss_clear"
            elif self.world.done:
                self.outcome = "timer_clear"
        if self.outcome and self.outcome!="death":
            self.build.bank += sum(o["material_value"] for o in self.state["pickups"])
            self.build.harvest()
        return self.outcome

    def report(self):
        return dict(wave=self.wave,outcome=self.outcome,seconds=round(self.world.elapsed,3),
                    kills=self.kills,bosses_killed=self.boss_kills,bosses_scheduled=self.bosses,
                    hp=self.player["health"],damage_taken=self.damage,materials_picked_up=self.income,
                    cash=self.build.cash,bank=self.build.bank,levels=self.build.level-self.level,
                    crates=self.crates,opening=self.opening)
