"""Continuous offline campaign with independent movement and menu decisions."""
from math import hypot
import gymnasium as gym
import numpy as np
from v4.combat_base import FullArenaCombatVectorizer
from .battle import Battle
from .economy import ACTIONS, CHARACTERS, STATS, WEAPONS, Build, Market
from .motion import ACTION_VECTORS, STEP, xy, clamp, bounds

PHASES = ("combat","item_found","upgrade","shop","done")
CARD_WIDTH = 5+len(STATS)+len(WEAPONS)


class Campaign:
    def __init__(self,match,seed,until=20):
        if not 1<=until<=20:
            raise ValueError("Wave limit must be 1–20")
        self.build = Build(match)
        self.match,self.seed,self.until = match,seed,until
        self.events,self.waves = [],[]
        self.phase = "combat"
        self.outcome = None
        self.menu = None
        self.previous = 0
        self.battle = Battle(self.build,1,seed)

    def mask(self):
        if self.phase=="combat":
            return [True]*9+[False]*(ACTIONS-9)
        if self.phase=="done":
            return [False]*ACTIONS
        return self.menu.mask()

    def step(self,action):
        if self.phase=="done":
            raise RuntimeError("Reset after an episode")
        if not isinstance(action,(int,np.integer)) or not 0<=action<ACTIONS or not self.mask()[action]:
            raise ValueError("Action unavailable in current phase")
        action = int(action)
        battle,b = self.battle,self.build
        if self.phase!="combat":
            self.menu.act(action)
            self.events.append(self.menu.events[-1])
            self.phase = self.menu.phase
            if self.phase=="done":
                self.battle = Battle(b,battle.wave+1,self.seed)
                self.menu,self.phase,self.previous = None,"combat",0
            return 0.
        self.previous = action
        status = battle.advance(action)
        # One point of survival per full wave and one per clear. Menus have
        # no intrinsic reward. Their choices must pay off in subsequent combat.
        reward = STEP/battle.state["wave"]["duration"]
        if status:
            self.waves.append(battle.report())
            if status=="death":
                self.outcome,self.phase = "death","done"
                return reward-1.
            reward += 1.
            if status=="boss_clear":
                # Early victory earns the remaining survival time too.
                reward += max(0.,battle.state["wave"]["time_left"])/battle.state["wave"]["duration"]
            if battle.wave==self.until:
                self.phase = "done"
                self.outcome = status if self.until==20 else "truncated"
                hp = battle.player
                progress = b.level + b.xp/(b.level+4)**2
                # Bounded survival and XP tie-break only after clearing the timer.
                bonus = .1*hp["health"]/hp["max_health"] + .05*min(1,progress/25)
                return reward+(5. if self.until==20 else 0.)+bonus
            self.menu = Market(b,battle.wave,self.seed,b.level-battle.level,battle.crates)
            self.phase = self.menu.phase
        return reward

    def describe(self):
        return dict(source="offline_simulation",seed=self.seed,match=self.match,
                    character=self.build.character,danger=self.build.danger,
                    outcome=self.outcome,waves=self.waves,events=self.events)


def card_values(c,menu):
    if not c:
        return [0.]*CARD_WIDTH
    return [1.,menu.cost(c),int(c["locked"]),c["tier"]+1,c["base"],
            *(c["delta"][k] for k in STATS),*(int(c["weapon"]==k) for k in WEAPONS)]


class CampaignEnv(gym.Env):
    """The action mask selects the legal outputs of two independent policies."""
    def __init__(self,match=15,until=20):
        self.match,self.until = match,until
        self.encoder = FullArenaCombatVectorizer()
        self.action_space = gym.spaces.Discrete(ACTIONS)
        self.observation_space = gym.spaces.Dict(dict(
            phase=gym.spaces.Discrete(len(PHASES)),
            character=gym.spaces.Discrete(len(CHARACTERS)),
            combat=gym.spaces.Box(-1.,1.,(self.encoder.observation_size,),np.float32),
            build=gym.spaces.Box(-np.inf,np.inf,(12+len(STATS),),np.float32),
            weapons=gym.spaces.Box(0,4,(6,len(WEAPONS)),np.float32),
            cards=gym.spaces.Box(-np.inf,np.inf,(4,CARD_WIDTH),np.float32),
            mask=gym.spaces.MultiBinary(ACTIONS)))

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(2**31))
        self.game = Campaign(self.match,seed,self.until)
        return self.observe(),{}

    def observe(self):
        game = self.game
        menu,b = game.menu,game.build
        stats = b.effective()
        weapons = np.zeros((6,len(WEAPONS)),dtype="f")
        for i,(key,tier) in enumerate(b.weapons):
            weapons[i,list(WEAPONS).index(key)] = tier+1
        cards = np.zeros((4,CARD_WIDTH),dtype="f")
        if menu:
            for i,c in enumerate(menu.cards):
                cards[i] = card_values(c,menu)
        build = [game.battle.wave,b.danger,b.cash,b.bank,b.level,b.xp,b.limit,
                 menu.fee if menu else 0,menu.levels if menu else 0,menu.crates if menu else 0,
                 menu.free if menu else 0,menu.paid if menu else 0,*(stats[k] for k in STATS)]
        combat = (self.encoder.build(game.battle.state,game.previous) if game.phase=="combat"
                  else np.zeros(self.encoder.observation_size,np.float32))
        return dict(phase=PHASES.index(game.phase),character=CHARACTERS.index(b.character),
                    combat=combat,build=np.asarray(build,dtype="f"),
                    weapons=weapons,cards=cards,mask=np.asarray(game.mask(),dtype=np.int8))

    def step(self,action):
        reward = self.game.step(action)
        cutoff = self.game.outcome=="truncated"
        terminal = self.game.phase=="done" and not cutoff
        return self.observe(),reward,terminal,cutoff,dict(outcome=self.game.outcome)


def movement_features(state,previous):
    """Nine routes scored from current visible objects only."""
    p = state["player"]
    x,y = xy(p)
    bx,by = bounds(state)
    speed = state["combat"]["move_speed"]
    burst = state["combat"]["character_id"]=="character_bull"
    nearby = []
    for o in state["enemies"]+state["projectiles"]:
        a,b = xy(o)
        if hypot(a-x,b-y)<440:
            u,v = xy(o,"velocity")
            nearby.append((a-x,b-y,u,v,o["radius"]+p["radius"],o.get("hostile",False)))
    goal = min(((hypot(a-x,b-y),a-x,b-y) for a,b in map(xy,state["pickups"])),default=(0,0,0))
    d,gx,gy = goal
    result = []
    for i,(u,v) in ACTION_VECTORS.items():
        dx = clamp(x+.24*speed*u,bx)-x
        dy = clamp(y+.24*speed*v,by)-y
        edge = min(x+dx-bx[0],bx[1]-x-dx,y+dy-by[0],by[1]-y-dy)
        danger,space = 0.,0.
        for a,b,vx,vy,r,bullet in nearby:
            gap = min(hypot(a+q*(vx*.24-dx),b+q*(vy*.24-dy))-r for q in (.4,1.))
            scale = (-.18 if burst and not bullet and p["health"]>.55*p["max_health"] else 1.)
            danger += scale*max(0,1-gap/55)
            space += scale*max(0,1-gap/180)
        progress = (d-hypot(gx-dx,gy-dy))/100 if d else 0.
        radial = (x-1024)*v-(y-768)*u
        result.append([danger,space,progress,min(1,edge/135),int(i==previous),
                       radial/1000,int(bool(i)),hypot(dx,dy)/100])
    return result


def menu_features(menu):
    """Per-action preferences. No seed, upcoming offers or future rewards."""
    b = menu.build
    out = [[0.]*12 for _ in range(ACTIONS)]
    for i,c in enumerate(menu.cards):
        if not c:
            continue
        d = c["delta"]
        w = c["weapon"]
        burst = not b.limit
        off = d["ranged_damage"]+(d["elemental_damage"]+d["melee_damage"] if burst else 0)
        out[i] = [int(bool(w))*(1+.4*c["tier"]),int(w=="weapon_smg"),
            off,d["percent_damage"]/5,d["attack_speed"]/5 if not burst else 0.,
            d["armor"]+.25*d["dodge"],d["max_hp"]/3+d["hp_start_next_wave"]/25,d["hp_regeneration"]/2,
            d["speed"]/5,(d["harvesting"]-d["items_price"])*max(0,14-menu.wave)/50,
            menu.cost(c)/max(1,b.cash),0.]
    out[4][-1] = max(0.,1-menu.paid/3) if b.cash>=menu.fee+20+menu.wave*2 else 0.
    return out
