from guide import *
PROFILES.update(surge=(1.08,1.52,1.05,1.48,1.09,1.5,1.5),swift=(1.1,1.4,1.15,1.8,1.08,1,1.3))
class Phase(Guided):
    def style(self,g,w):
        key=g.cfg.split(':')[1]
        if key in STYLES:return STYLES[key]
        if w<=8:return (8.,1.4,0,.5,1,1)
        if w in (10,12,13,15,17):return (6.,1.8,1.0,1.2,1,1)
        if w==20:return (0,1.2,1,2,1,1)
        if key=='sweep':return (2.5,3.3,6,3,1.25,1)
        if key=='sprint':return (1.4,3,10,4,1.4,1)
        if key=='flex':return (4,3.4,3.5,3.8,1.3,1)
        if key=='slow':return (1,2,3,5,1,1)
        raise ValueError(key)
