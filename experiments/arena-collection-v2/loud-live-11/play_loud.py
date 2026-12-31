"""Evaluate the selected Loud + SMG controller offline, without live game input."""
import argparse,json
from route import Route,D,r,audit,verify
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--name',default='holdout')
    a.add_argument('--count',type=int,default=128)
    a.add_argument('--start',type=int,default=9730001)
    args=a.parse_args()
    assert args.name.isalnum()
    assert json.loads(json.dumps(audit()))==r.read(D/'audit.json')
    verify(args.name,'burst:radius',args.count,args.start,Route)
