"""Check a locked Loud policy on independent full-game seeds."""
from sweep import Sweep,verify,D,r,audit
import argparse,json
class Final(Sweep):
    def style(self,g,w):
        if w==14:return (0,4,28,5,1.25,.64)
        if w==19:return (0,3,24,4,1,.50)
        return super().style(g,w)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--name',default='evaluation')
    a.add_argument('--count',type=int,default=128)
    a.add_argument('--start',type=int,default=9130001)
    args=a.parse_args()
    assert args.name.isalnum()
    assert json.loads(json.dumps(audit()))==r.read(D/'audit.json')
    verify(args.name,'runner:curve',args.count,args.start,Final)
