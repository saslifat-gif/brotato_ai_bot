from tune import *
import ctypes as ct
from native import WIDTH
from build_turn import build
if not (D/'turn.dll').exists():build()
lib=ct.CDLL(str(D/'turn.dll'))
P=ct.c_void_p
lib.steer.argtypes=[P,ct.c_int,P,P,P];lib.steer.restype=None
# pickup attraction, heading continuity, orbit, avoidance, model scale, target radius (1 is default)
STYLES=dict(base=(0,0,0,0,1,1),farm=(6,1.2,0,0,1,1),flow=(0,2.7,3.5,2.5,1,1),both=(6,2.7,3.5,2.5,1,1),
           kite=(3,3,6,3,1,1))
class Guided(Batch):
    def style(self,g,w):return STYLES[g.cfg.split(':')[1]]
    def guide(self,games,w,obs,adj):
        styles=np.array([self.style(g,w) for g in games],dtype=np.float64)
        assert styles.shape==(len(games),6)
        def steer(lane,a,k):
            lib.steer(lane.ptr,k,adj.ctypes.data+36*a,styles.ctypes.data+48*a,obs.ctypes.data+4*a*WIDTH)
        return steer
