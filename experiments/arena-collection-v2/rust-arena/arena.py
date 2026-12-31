"""Offline Rust wave adapter. Schedule inputs never enter the controller's state."""
import ctypes as ct
from collections import Counter
from functools import lru_cache
import os,sys,math,random,bisect,itertools
import numpy as np
from fit import HERE,ROOT,read,frames,checked,modifiers,TRAIN,HOLDOUT

PROFILE=read(HERE/'profile.json')
if set(map(int,PROFILE['fit_sources']))!=set(TRAIN) or HOLDOUT in TRAIN:
    raise ValueError('Invalid recording split, refit first')
suffix='dll' if os.name=='nt' else 'dylib' if sys.platform=='darwin' else 'so'
library=('' if os.name=='nt' else 'lib')+'loud_arena.'+suffix
lib=ct.CDLL(str(HERE/'target/release'/library))
P=ct.c_void_p;I=ct.c_int;Z=ct.c_size_t
for k,ret,args in [('new',P,[ct.c_uint64,P,P,Z,P,Z]),('step',I,[P,Z]),('read',I,[P,P]),
                   ('view',I,[P,P]),('free',None,[P])]:
    f=getattr(lib,'arena_'+k);f.restype=ret;f.argtypes=args
TRACE=('ticks status elapsed left hp maxhp cash bank level xp raw_hp kills bosskills damage income crates '
       'x y vx vy enemies shots pickups fired hits buffs spawned').split()
OUTCOMES=('running','death','timer_clear','boss_clear')
DASH={'charger':(400,900,300),'horned_charger':(425,925,300),'bruiser':(300,1000,500),'horned_bruiser':(300,1000,500)}
BOOST={'pursuer':(1379,35),'helmet_alien':(252,30),'tentacle':(1470,30),'spawner':(91,26),'junkie':(242,30)}

def schedule(seed,w,extra,variant=None,enemy_health=0):
    wave=PROFILE['waves'][str(w)]
    patterns=list(PROFILE['patterns'].values())
    tag=variant or random.Random(f'{seed}/theme').choice(patterns)[w-1]
    plan=wave['variants'][tag]
    rng=random.Random(f'{seed}/{w}/schedule')
    events=[];hp_mult=max(.1,1+enemy_health/100)
    def add(t,name,major=False):
        hp,dmg,r,v,boss,elite=wave['species'][name]
        kind=0;shot=rush=reach=0
        if major:kind=5;shot=wave['shot_speed']
        elif name=='pursuer':kind=1;v=150
        elif name=='buffer':kind=2
        elif name in DASH:kind=3;v,rush,reach=DASH[name]
        elif name in ('junkie','spitter'):kind=4;shot=wave['shot_speed']
        elif name=='slasher_egg':kind=6
        boost,boost_dmg=BOOST.get(name,(0,0)) if w==17 else (0,0)
        events.append((t,rng.uniform(620,1090),round(hp*hp_mult),dmg,r,v,kind,int(w==20 and major),
                       shot,rush,reach,round(boost*hp_mult),boost_dmg))
    if plan['major']:
        for name,t in rng.choice(plan['major']).items():add(t,name,True)
    bins=plan['bins']
    for j,(rate,mix,_,observed) in enumerate(bins):
        count=int(max(0,rate*(1+extra/100))+rng.random())
        if not count:continue
        if not mix:
            valid=[k for k,b in enumerate(bins) if b[1]]
            if not valid:continue
            mix=bins[min(valid,key=lambda k:abs(j-k))][1]
        names=list(mix)
        # Stratified counts retain small support groups even in a mixed bin.
        offset=rng.random()
        cdf=list(itertools.accumulate(mix.values()))
        for i in range(count):
            name=names[bisect.bisect_right(cdf,(i+offset)*cdf[-1]/count)]
            add(min(wave['map'][2]-.01,2*j+rng.random()*min(2,wave['map'][2]-2*j)),name)
    return tag,sorted(events)

class Wave:
    def __init__(self,seed,w,stats,weapons,cash=0,bank=0,level=0,xp=0,variant=None,hp=None):
        if not 1<=w<=20 or not 0<=seed<2**63:raise ValueError('Wave or seed out of range')
        s=Counter(stats)
        self.w=w;self.seed=seed
        width,height,dur=PROFILE['waves'][str(w)]['map']
        self.tag,events=schedule(seed,w,s['number_of_enemies'],variant,s['enemy_health'])
        self.reach=max((g['range'] for g in weapons),default=170)
        self.cfg=np.array([width,height,dur,w,max(140,math.floor(450+4.5*s['speed'])),s['max_hp'] if hp is None else hp,
            s['max_hp'],s['armor'],s['dodge']/100,s['lifesteal']/100,s['hp_regeneration'],max(37,120*(1+s['pickup_range']/100)),
            s['luck'],cash,bank,level,xp,max(0,1+s['xp_gain']/100),PROFILE['bullet_speed'],s['torture'],s['blood_donation'],s['hp_cap'] or 99999999,
            s['piercing'],s['piercing_damage'],s['remove_speed']],dtype='d')
        guns=[]
        for g in weapons:
            if g['id']!='weapon_smg':raise ValueError('Only the SMG is calibrated')
            frames=g['cooldown_frames']
            rate=PROFILE['rates'].get(str(frames),[60/(2.5*frames+2)])[0]
            guns.append([g['damage'],g['range'],1/rate,max(0,g['crit_chance']),g['crit_damage']])
        guns=np.asarray(guns,dtype='d').reshape(-1,5)
        plan=np.array(events,dtype='d').reshape(-1,13)
        if self.cfg.shape!=(25,) or len(TRACE)!=27:raise RuntimeError('ABI mismatch')
        self.ptr=lib.arena_new(seed^(w<<48),self.cfg.ctypes.data,guns.ctypes.data,len(guns),plan.ctypes.data,len(plan))
        if not self.ptr:raise ValueError('Rejected Rust scenario')
        self._row=np.empty(27,'d');self._frame=np.zeros((257,10),'f')
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):
        if self.ptr:lib.arena_free(self.ptr);self.ptr=None
    def step(self,a):
        if not isinstance(a,(int,np.integer)) or not 0<=a<9:raise ValueError('Expected action 0..8')
        status=lib.arena_step(self.ptr,int(a))
        if status<0:raise RuntimeError('Wave not active')
        return status
    def result(self):
        if lib.arena_read(self.ptr,self._row.ctypes.data):raise RuntimeError('Wave closed')
        q=dict(zip(TRACE,self._row.tolist()))
        q.update(outcome=OUTCOMES[int(q['status'])],seed=self.seed,wave=self.w,variant=self.tag)
        return q
    def state(self):
        # Live bridge vocabulary. Exclude future events, scores, model IDs and RNG.
        n=lib.arena_view(self.ptr,self._frame.ctypes.data)
        if not 1<=n<=257:raise RuntimeError('Invalid Rust frame')
        q=self.result()
        x,y,width,height,hp,mx,v,prev,w,dur=self._frame[0].tolist()
        s=dict(phase='combat',tick=int(q['ticks']),published_at_ms=round(q['elapsed']*1000),
            player=dict(position=dict(x=x,y=y),velocity=dict(x=q['vx'],y=q['vy']),radius=21,health=hp,max_health=mx),
            arena=dict(width=width,height=height),wave=dict(number=self.w,duration=dur,time_left=q['left'],is_horde=self.tag=='horde'),
            counters=dict(kills=int(q['kills']),materials=int(q['cash'])),
            combat=dict(character_id='character_loud',move_speed=v,weapon_range=self.reach),
            enemies=[],projectiles=[],pickups=[],attack_indicators=[])
        for i,(kind,px,py,u,v,r,dmg,_,__,major) in enumerate(self._frame[1:n].tolist()):
            obj=dict(position=dict(x=px,y=py),velocity=dict(x=u,y=v),radius=r)
            if kind==1:
                obj.update(contact_damage=dmg,is_elite=major>0 and w<20,is_boss=major>0 and w==20,health=major)
                s['enemies'].append(obj)
            elif kind==2:
                obj.update(hostile=True,runtime_id=str(i),id='enemy_shot')
                s['projectiles'].append(obj)
            else:
                obj.update(category='material')
                s['pickups'].append(obj)
        return s

@lru_cache(maxsize=12)
def opening(match,w):
    path=checked(match);v=read(path/'verified.json')
    if v['character']!='Loud' or v['weapon']!='SMG':raise ValueError('Expected a completed Loud SMG match')
    first=next(s for s in frames(match) if s['wave']['number']==w)
    guns=first['combat']['weapons']
    if w==1:return dict(stats=dict(max_hp=10,number_of_enemies=50),weapons=guns,cash=first['counters']['materials'])
    prev=read(path/'builds.json')[str(w-1)]
    s=Counter(prev['stats']);s.update(modifiers(path)[w])
    s['blood_donation']=prev['items'].count('item_blood_donation')
    tag='boss' if w==20 else 'elite' if w in prev['elite_waves'] else 'horde' if w in prev['hordes'] else 'normal'
    s['max_hp']=min(s['max_hp'],s['hp_cap'] or s['max_hp'])
    s['remove_speed']=5*prev['items'].count('item_ugly_tooth')
    if s['max_hp']!=first['player']['max_health'] or len(guns)!=len(prev['weapons']):raise ValueError('Invalid wave boundary')
    return dict(stats=s,weapons=guns,cash=prev['gold'],level=prev['level'],bank=prev['bag_after_wave'],variant=tag,hp=first['player']['health'])
