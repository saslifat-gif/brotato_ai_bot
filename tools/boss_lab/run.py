import ctypes as ct, numpy as np,sys,time,os,json,csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
lib=ct.CDLL('./sim.so')
P=ct.c_void_p
lib.observe_all.argtypes=[P,P,ct.c_int]
lib.move_all.argtypes=[P,P,P,ct.c_int]
for name in ('observe_all','move_all','start','flush_trace'):getattr(lib,name).restype=None
fields='ticks hp damage kills warning_loss shot_loss elite_body_loss survived contact_ticks hits'.split()
def run(wave,seed,n,net=None,training=False,check=False,record=None):
    limit=1440 if wave==18 else 2160
    lib.start(wave,seed,n)
    x=np.zeros((n,216),'f');y=np.zeros((n,9),'f');metrics=np.zeros((n,10),'f');moves=np.zeros(n,'i')
    X=[];Y=[];prev=0
    if record:
        sys.stdout.flush();old=os.dup(1);f=open(record,'wb');os.dup2(f.fileno(),1)
    try:
        for t in range(limit):
            labels=(training and t%3==0) or check
            if labels:y.fill(-1)
            if net is not None or labels:x.fill(0)
            lib.observe_all(x.ctypes.data if net is not None or labels else None,y.ctypes.data if labels else None,12 if check else 6)
            if training and labels:
                valid=(y[:,0]>=0)&(t>=36)
                X.append(x[valid]);Y.append(y[valid])
            if net is not None:
                cost=net(x)
                assert cost.dtype==np.float32 and cost.flags.c_contiguous
            lib.move_all(cost.ctypes.data if net is not None else None,metrics.ctypes.data,moves.ctypes.data,bool(record))
            if check:
                if metrics[0,2]>prev:
                    print(wave,'hit',t+1,'move',moves[0],'first contact in 12 ticks by move',y[0].astype(int),'0=clear', file=sys.stderr)
                prev=metrics[0,2]
            if not metrics[:,7].any(): break
    finally:
        if record:
            lib.flush_trace();os.dup2(old,1);os.close(old);f.close()
            p=Path(record);p.write_bytes(b'['+p.read_bytes()+b']')
    if training:return np.vstack(X),np.vstack(Y)
    return metrics
if __name__=='__main__':
    for w,seed in [(18,181),(20,183)]:
        print(run(w,seed,1,check=True,record='base%d.json'%w))
    for w in [18,20]:
        start=time.time()
        x,y=run(w,2000,40,training=True)
        print(w,len(x),(y>0).mean(),time.time()-start,flush=True)
        np.savez('train%d.npz'%w,x=x,y=y)
