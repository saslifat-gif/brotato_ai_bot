"""Rescore the proposed move against swept paths of visible hazards."""
import ctypes as ct
from burst import *
from build_route import build
from native import np
if not (D/'route.dll').exists():build()
route=ct.CDLL(str(D/'route.dll'))
route.choose.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*5;route.choose.restype=ct.c_int
# radius, angular preference, risk cost, heading persistence, MPC bonus, seconds ahead
options=dict(fast=(0,0,0,0,0,0),radius=(.70,6,2.5,1,1,.65),wide=(.82,6,2,2,1,.72),
   inside=(.53,5,2,1.6,1,.55),lean=(.64,4,2.1,1,2.5,.72),persist=(.74,7,1.15,2,.6,.72),
   circle=(.60,8,1.7,1,1,.60),dodge=(.66,4,4,1,1,.52))
class Route(Burst):
    def style(self,g,w):
        if w==14:return (0,5,56,5,1.2,.60)
        return super().style(g,w)
    def setting(self,g,w):return options[g.cfg.split(':')[1]]
    def planner(self,games,w):
        if w not in (14,19):return None
        settings=np.array([self.setting(g,w) for g in games],dtype=np.float64)
        assert settings.shape==(len(games),6)
        def decide(lane,a,k,adj,draw,rec,force):
            err=route.choose(lane.ptr,k,adj,draw,rec,force,settings.ctypes.data+a*48)
            if err:raise RuntimeError(err)
        return decide
if __name__=='__main__':
    import compare
    compare.Phase=Route
    compare.settings=options
    compare.compare('validation',14)
    compare.compare('validation',19)
