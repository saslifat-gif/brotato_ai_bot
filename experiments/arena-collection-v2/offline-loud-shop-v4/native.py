"""Native Loud SMG lanes. Public entry points validate buffer sizes before ctypes."""
import ctypes as ct
import math,shutil
import numpy as np
import runner as r
from v4.hf_move import D as MPC,small_net
from common_arena.actors import CHARGES,BODY,PURSUIT
from common_arena.motion import ACTION_VECTORS,STEP
from common_arena.battle import Battle
P=ct.c_void_p
I=ct.c_int
WIDTH=1370
AGES=tuple(small_net.AGES)
TRACE=('ticks status elapsed left hp maxhp cash bank level xp raw_hp kills bosskills damage income crates x y u v enemies shots pickups physical').split()
native=ct.CDLL(str(r.CODE/'combat.dll'))
for name,sig in dict(create='ipp',destroy='p',start='pippipip',observe='pip',tick='pippppp',result='pip').items():
    f=getattr(native,name)
    f.argtypes=[I if t=='i' else P for t in sig]
    f.restype=P if name=='create' else I if name in ('start','tick') else None

# Exact spawn identities are used only by the simulator, never as policy features.
W17_ROLE={k:i+1 for i,k in enumerate(('pursuer','buffer','helmet_alien','spawner','tentacle','junkie'))}
W17_TRACE='pursuers buffers boosted_pursuers fast_pursuers pursuer_hits fastest'.split()
native.pursuit_width.restype=I
if native.pursuit_width()!=18:raise RuntimeError('Use this fork’s matching combat, turn and route builds')
native.pursuit_result.argtypes=[P,I,P]
native.pursuit_result.restype=None

def spawn_row(entry,enabled=False):
    t,s,angle,d=entry
    name=s['id']
    walk,rush,reach=CHARGES.get(name,(s['speed'],0,0))
    return (t,(620+d*470)*math.cos(math.tau*angle),(620+d*470)*math.sin(math.tau*angle),
            d,s['max_health'],s['radius'],s['contact_damage'],walk,bool(s['is_boss']),bool(s['is_elite']),
            bool(s['is_elite'] or s['is_boss'] or name in ('spitter','junkie')),
            BODY.get(name,min(20.,s['radius'])),name in PURSUIT,walk,rush,reach,name in ('baby_alien','helmet_alien'),
            W17_ROLE.get(name,0) if enabled and not (s['is_boss'] or s['is_elite']) else 0)

class Lanes:
    def __init__(self,n,worker=0):
        assert 1<=n<=128 and 0<=worker<16
        self.n=n
        dll=r.CODE/f'rounded-{worker}.dll'
        if not dll.exists():shutil.copyfile(MPC/'rounded.dll',dll)
        assert r.digest(dll)==r.digest(MPC/'rounded.dll')
        self.live=lib=ct.CDLL(str(dll))
        fn=(P*3)(*[ct.cast(getattr(lib,name),P) for name in ('observe_live','pressure','choose_live')])
        dirs=np.array([ACTION_VECTORS[i] for i in range(9)],dtype='d')
        self.ptr=native.create(n,dirs.ctypes.data,fn)
        if not self.ptr:raise MemoryError('native lane allocation')
    def close(self):
        if self.ptr:native.destroy(self.ptr);self.ptr=None
    def start(self,i,b):
        build=b.build
        assert self.ptr and 0<=i<self.n and build.character=='character_loud'
        assert all(k=='weapon_smg' for k,t in build.weapons) and not any(build.per_level.values())
        s=b.stats;scene=b.state;arena=scene['arena'];wave=scene['wave'];combat=scene['combat']
        params=np.array([arena['width'],arena['height'],wave['duration'],b.wave,wave['is_horde'],combat['move_speed'],
            b.player['health'],b.player['max_health'],s['armor'],min(.6,s['dodge']/100),s['lifesteal']/100,
            s['hp_regeneration'],max(37,120*(1+s['pickup_range']/100)),min(.05,.002*(1+max(0,s['luck'])/100)),
            build.cash,build.bank,build.xp,build.level,max(0,1+build.stats['xp_gain']/100),build.hp_cap,build.stats['max_hp'],combat['weapon_range'],
            s['torture'],s['lose_hp_per_second']],dtype='d')
        rng=np.array([v.getstate()[1] for v in (b.rng,b.drops)],dtype=np.uint32)
        guns=np.array([[g['damage'],g['range'],(g['cooldown_frames']+1)/60,g['crit_chance'],g['crit_damage'],g['cooldown_seconds']] for g in b.world.fire.guns],dtype='d').reshape(-1,6)
        enabled=(build.danger==5 and b.wave==17)
        plan=np.array([spawn_row(e,enabled) for e in b.spawns],dtype='d').reshape(-1,18)
        assert params.size==24 and rng.shape==(2,625) and guns.shape==(len(build.weapons),6)
        if native.start(self.ptr,i,params.ctypes.data,rng.ctypes.data,len(guns),guns.ctypes.data,len(plan),plan.ctypes.data):
            raise ValueError('invalid lane, weapon or spawn count')
    def result(self,i):
        assert self.ptr and 0<=i<self.n
        row=np.empty(len(TRACE),dtype='d')
        native.result(self.ptr,i,row.ctypes.data)
        return dict(zip(TRACE,row.tolist()))
    def pursuit_result(self,i):
        assert self.ptr and 0<=i<self.n
        row=np.empty(len(W17_TRACE),dtype='d')
        native.pursuit_result(self.ptr,i,row.ctypes.data)
        return dict(zip(W17_TRACE,row.tolist()))
    def forced(self,actions):
        action=np.ascontiguousarray(actions,dtype=np.int32)
        assert self.ptr and action.ndim==1 and len(action)<=self.n
        status=np.zeros(len(action),np.int32)
        err=native.tick(self.ptr,len(action),None,None,None,status.ctypes.data,action.ctypes.data)
        if err:raise RuntimeError(err)
        return status

def finish_wave(game,row):
    """Use the original Campaign.step and Market transitions at the boundary."""
    b=game.battle;build=b.build
    assert row['status'] in (1,2,3)
    b.outcome=('','death','timer_clear','boss_clear')[int(row['status'])]
    b.world.elapsed=row['elapsed']; b.state['wave']['time_left']=row['left']
    b.player.update(health=int(row['hp']),max_health=int(row['maxhp']))
    b.kills,b.boss_kills,b.damage,b.income,b.crates=[int(row[k]) for k in ('kills','bosskills','damage','income','crates')]
    build.cash=int(row['cash']);build.bank=int(row['bank']);build.level=int(row['level']);build.xp=row['xp']
    build.stats['max_hp']=int(row['raw_hp'])
    if b.outcome!='death':build.harvest()
    b.advance=lambda action:b.outcome
    pre=(int(row['ticks'])-1)*(STEP/b.state['wave']['duration'])
    return pre+game.step(0)
