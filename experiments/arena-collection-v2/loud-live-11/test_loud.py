"""Run the Loud SMG candidate on unseen campaign seeds."""
import argparse,json
from burst import Burst,verify,D,r,audit
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--name',default='validation')
    a.add_argument('--count',type=int,default=128)
    a.add_argument('--start',type=int,default=9420001)
    args=a.parse_args()
    assert args.name.isalnum()
    assert json.loads(json.dumps(audit()))==r.read(D/'audit.json')
    verify(args.name,'burst:fast',args.count,args.start,Burst)
