"""Use session() for motion-corrected Flint physics. No optimizer or deployment."""
import sys,ctypes as ct
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
D=Path(__file__).resolve().parent
BASE=D.parent/'volumes'
sys.path.insert(0,str(BASE))
import volume_model as base
from volume_model import games,make,training_stats,report,sw,digest,save,torch,ROOT,g
OUT=ROOT/'target/cadence9101'
DLL=OUT/'cadence.dll'
META=sw.read(OUT/'motion.json')
assert digest(DLL)==META['dll'] and digest(BASE/'geometry.json')==META['geometry']
assert digest(D/'build_motion.py')==META['builder']
assert all(digest(D/name)==sha for name,sha in META['sources'].items())
from events import schedule
NAMES=list(META['stats'])
assert NAMES==base.names+['monk','gargoyle']
shapes=sw.read(BASE/'geometry.json')['data']['enemies']
shapes.update(META['extended'])
profiles={k:dict(id=k,radius=shapes[k][1][2],speed=v['speed'],max_health=1,contact_damage=1,
            is_elite=k in ('mom','monk','colossus','gargoyle'),is_boss=k in ('invoker','predator'))
            for k,v in META['stats'].items()}

api=ct.CDLL(str(DLL))
for k in ('observe_plus','steer_plus','labels','describe_live','revise_live','plan_plus','set_shapes'):
    old=getattr(base.api,k);new=getattr(api,k)
    new.argtypes=old.argtypes;new.restype=old.restype
P=ct.c_void_p;I=ct.c_int
api.set_motion.argtypes=[P,I,ct.c_uint32,ct.c_double,ct.c_double];api.set_motion.restype=I
api.motion_counts.argtypes=[P,I,P];api.motion_counts.restype=I
api.speed_sample.argtypes=[I,ct.c_uint32,I,ct.c_double,I];api.speed_sample.restype=ct.c_double
api.replay_mob.argtypes=[P,P,I];api.replay_mob.restype=I
api.set_scenario.argtypes=[P,I,I];api.set_scenario.restype=I
api.cadence_counts.argtypes=[P,I,P];api.cadence_counts.restype=I
assert api.cadence_tests()==api.attack_tests()==api.motion_tests()==api.tests()==api.volume_tests(*map(base.names.index,['charger','bruiser','baby_alien']))==0
class Worker(base.VolumeWorker):
    def start(self,i,b):
        scripted=getattr(b,'recorded_spawns',False)
        if not scripted:
            b.spawns,horde=schedule(META,profiles,b.motion_seed,b.wave,b.stats['number_of_enemies'],getattr(b,'events_override',None))
            b.state['wave']['is_horde']=horde
        super().start(i,b)
        assert api.set_scenario(self.ptr,i,int(scripted))==0
        rc=api.set_motion(self.ptr,i,b.motion_seed,b.stats.get('enemy_speed',0),b.stats.get('enemy_health',0))
        if rc:raise RuntimeError(('motion',rc,b.wave))
    def result(self,i):
        row=super().result(i)
        c=np.empty(7,dtype=np.int32)
        assert api.motion_counts(self.ptr,i,c.ctypes.data)==0 and c[0]==row['spawned']
        row.update(dict(zip(('motion_spawns','speed_boosts','charges','pursuit_resets','enemy_bullets','slashes','pillars'),map(int,c))))
        z=np.empty(4,np.int32)
        assert api.cadence_counts(self.ptr,i,z.ctypes.data)==0
        row.update(zip(('material_value_spawned','children','hatched','suppressed'),map(int,z)))
        return row
class Controller(base.Controller):
    def combat(self,games,w,**kw):
        for game in games:game.battle.motion_seed=int(game.seed)
        rows,z=super().combat(games,w,**kw)
        for game,row in zip(games,rows):
            game.routes[-1].update({k:row[k] for k in ('motion_spawns','speed_boosts','charges','pursuit_resets','enemy_bullets','slashes','pillars','material_value_spawned','children','hatched','suppressed')})
        return rows,z

@contextmanager
def session(network,learn=False,calibrating=False):
    # Local process only. Identity action callback, no MPC. All arena entry
    # points (including the cloned branches) must refer to one layout.
    with patch.object(base,'VolumeWorker',Worker),patch.object(base,'Controller',Controller),\
         patch.object(base,'api',api),patch.object(base,'names',NAMES),base.session(network,learn,calibrating) as engine:
        assert all(type(x) is Worker for x in engine.lanes)
        assert base.sensors.lib is base.policy.lib is base.m.native.native is api
        yield engine
