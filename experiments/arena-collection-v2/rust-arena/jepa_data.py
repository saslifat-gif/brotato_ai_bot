"""Generate isolated, all-action JEPA supervision for Loud + Ghost Flint."""
from pathlib import Path
import time, json, ctypes as ct, gc
import flint_train as ft
import flint100_worker as sw
from flint_trial import torch, D, digest, tune, score, HERE
import batch, native, numpy as np

OUT=HERE/'runs/flint-jepa-85110001'
DLL=HERE/'target/jepa8511/futures.dll'
TRAIN=85110001
HOLD=85210001
TEST=85310001
NTRAIN,NHOLD=96,32
ORIGINAL=native.native

def instrument():
    lib=ct.CDLL(str(DLL))
    for k in ('create','destroy','start','observe','tick','result'):
        getattr(lib,k).argtypes=getattr(ORIGINAL,k).argtypes
        getattr(lib,k).restype=getattr(ORIGINAL,k).restype
    lib.branches.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    lib.branches.restype=ct.c_int
    native.native=batch.native=lib

class Recorder(sw.Engine):
    def guide(self,games,w,obs,adj):
        steer=super().guide(games,w,obs,adj)
        seeds=np.array([g.seed for g in games],dtype=np.int64)
        valid=np.zeros(len(games),np.int32)
        y=np.empty((len(games),9,4,12),np.float32)
        records=self.records
        def record(lane,a,k):
            err=native.native.branches(lane.ptr,k,a+w*7,24,valid.ctypes.data+4*a,y.ctypes.data+4*432*a)
            if err:raise RuntimeError(('branch',err))
            ids=valid[a:a+k].nonzero()[0]+a
            if len(ids):
                # Only observations at t are policy inputs. Future features go to a separate label array.
                records.append((seeds[ids],obs[ids,:1360],y[ids]))
            steer(lane,a,k)
        return record

@torch.no_grad()
def check():
    # Compare stock DLL against this build with all-action probes enabled.
    def one(cls):
        e=cls(12,3,{'loud':ft.SOURCE})
        try:
            e.records=[]
            g=[sw.game(85410001+i,False,None) for i in range(12)]
            rows,_=e.combat(g,1)
            return rows,len(e.records)
        finally:e.close()
    a,n=one(sw.Engine)
    instrument()
    b,m=one(Recorder)
    assert n==0 and m>0 and a==b
    print('Stock vs label DLL: 12/12 complete first-wave records identical.',flush=True)

@torch.no_grad()
def collect():
    torch.manual_seed(TRAIN)
    tune.rank=score
    check()
    e=Recorder(128,4,{'loud':ft.SOURCE})
    e.records=[]
    start=time.monotonic()
    try:
        games=[sw.game(seed,False,None) for seed in [*range(TRAIN,TRAIN+NTRAIN),*range(HOLD,HOLD+NHOLD)]]
        assert set(g.seed for g in games).isdisjoint(sw.parent['train_seeds'])
        records,steps=ft.play(e,games,False,0,'JEPA LABELS')
        ft.save(OUT/'collection.json',dict(steps=steps,shop_calls=sum(r['shop_calls'] for r in records),
            games=records,weights=sw.parent['hashes'],fallback=False,source=digest(D/'combat.cpp'),
            stock=digest(D/'combat_v2.dll'),label_dll=digest(DLL),w9=sw.W9,parity=12))
        seed,x,y=[np.concatenate(group) for group in zip(*e.records)]
        assert np.isfinite(x).all() and np.isfinite(y).all() and (y[:,:,:,-2]>=0).all()
        assert (np.diff(y[:,:,:,-2],axis=2)>=0).all()
        assert len(np.unique(seed))==128
        np.savez(OUT/'targets.npz',seed=seed,x=x,y=y)
        print(f'JEPA | {len(seed):,} observations x 9 moves | {len(seed)*9:,} futures | {time.monotonic()-start:.0f}s',flush=True)
    finally:e.close()

if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    collect()
