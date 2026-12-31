from candidate import Candidate
from validate90 import verify
from phase import PROFILES,test,D,r,FAST
from opening import audit
PROFILES.update(tempo=(1.05,1.48,1.16,1.78,1.2,1.25,1.35),guard=(1.27,1.85,1.15,1.75,1.,1.4,1.38))
class LoudController(Candidate):
    def style(self,g,w):
        k=g.cfg.split(':')[1]
        if k=='transfer':return super().style(g,w)
        if w<=7:return (9,1.6,0,.6,1,1)
        if w in (8,10,12,13,15,17):return (6,2.4,2.5,2,1,1)
        if w in (9,11):return (1,4,20,5,1.3,1)
        if w==14:return (0,4,34,6,1.4,1)
        if w==20:return (0,2,2,3,1,1)
        return (0,4,26,7,1.3,1)
if __name__=='__main__':
    info=audit();print('audit',info,flush=True);r.save(D/'audit.json',info)
    test('pilot',['surge:transfer','surge:wide','tempo:wide','guard:wide'],16,8901001,LoudController)
