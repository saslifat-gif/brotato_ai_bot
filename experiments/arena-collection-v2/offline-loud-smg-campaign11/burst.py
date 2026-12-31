from evaluate import Final,verify,D,r,audit
from sweep import PROFILES,test
PROFILES.update(burst=(1.21,1.55,1.48,2.15,1.37,1.25,1.6),
                burst2=(1.25,1.65,1.64,1.85,1.22,1.5,1.5),
                rush=(1.03,1.32,1.53,2.08,1.62,1.25,1.55))
class Burst(Final):
    def style(self,g,w):
        if w==11:return (0,4,25,5,1.3,.61)
        if w==14:
            if g.cfg.endswith('direct'):return (0,3,48,3,1.3,.82)
            if g.cfg.endswith('fast'):return (0,5,56,5,1.2,.60)
        return super().style(g,w)
if __name__=='__main__':
    test('burst',['burst:curve','burst:fast','burst2:curve','rush:direct'],20,9141001,Burst)
