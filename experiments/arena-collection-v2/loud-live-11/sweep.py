from loud import *
PROFILES.update(runner=(1.2,1.5,1.4,2.25,1.16,1.3,1.55),
                drain=(1.4,2.25,1.1,1.85,1.08,1.35,1.6),
                tempo2=(1,1.4,1.35,2,1.58,1.35,1.6),
                speed=(1.0,1.6,1.3,3,1.0,1.3,1.8))
class Sweep(LoudController):
    def style(self,g,w):
        k=g.cfg.split(':')[1]
        if w<=7:return (10,1.6,0,.6,1,1)
        if w==8:return (7,2.5,3,2,1,1)
        if w in (9,11,16,18,19):return (0,4,28,5,1.25,.64)
        if w==14:return (0,3,48,3,1.3,.82) if k=='direct' else (0,6,26,8,1.4,.8)
        if w==20:return (0,2,2,3,1,1)
        return (5.5,2.4,5.2,2.1,1,1)
if __name__=='__main__':
    test('sweep',['runner:direct','drain:direct','tempo2:clear','speed:clear'],20,8903001,Sweep)
