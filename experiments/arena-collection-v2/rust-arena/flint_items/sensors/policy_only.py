"""MPC-free callback library, one independent instance per worker."""
from features import *
import shutil,subprocess
TARGET=ROOT/'target/policy8841'
POLICY=TARGET/'policy.dll'
def build():
    TARGET.mkdir(exist_ok=True,parents=True)
    base=ROOT.parent/'mpc-trial/tools/boss_lab/transformer_mpc'
    src=base/'source/builder-calibration'
    zig=ROOT.parent/'.builder-compiler/ziglang/zig.exe'
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-O3','-ffp-contract=off','-fno-fast-math','-mfma',
        '-DSTREAMER','-I'+str(base),'-I'+str(base/'jepa'),'-I'+str(src/'tools/boss_lab/boss_paths'),
        '-I'+str(src/'native'),'-shared',HERE/'policy_only.c','-o',POLICY],cwd=TARGET,check=True)

class PolicyWorker(m.Lanes):
    def __init__(self,n,worker):
        self.n=n
        path=TARGET/f'policy-{worker}.dll'
        if not path.exists():shutil.copyfile(POLICY,path)
        assert digest(path)==digest(POLICY)
        self.live=api=ct.CDLL(str(path))
        assert not any(hasattr(api,k) for k in ('set_costs','path_score','bind_rows','enriched_calls'))
        api.policy_calls.argtypes=[];api.policy_calls.restype=ct.c_longlong
        self.set=ct.cast(api.ignore_costs,P)
        cb=(P*3)(*[ct.cast(getattr(api,k),P) for k in ('observe_live','pressure','choose_live')])
        dirs=np.asarray([m.native.ACTION_VECTORS[i] for i in range(9)],dtype='d')
        self.ptr=m.native.native.create(n,dirs.ctypes.data,cb)
        if not self.ptr:raise MemoryError('native pool')

class PolicyBatch(g.Collector):
    def planner(self,games,w):
        # Zero reach disables select_move. No MPC or orbit-route override.
        # Keep only the existing collector and charge/fruit/crate safeguard.
        zero=np.zeros((len(games),6),dtype='d')
        unused=np.zeros((len(games),6),dtype='f')
        self.count=np.zeros((len(games),5),np.uint64)
        self.audit=np.zeros((len(games),2),np.uint64)
        def decide(lane,a,k,adj,draw,rec,force):
            err=lib.plan_plus(lane.ptr,k,adj,draw,rec,force,zero.ctypes.data+48*a,
                unused.ctypes.data+24*a,lane.set,self.count.ctypes.data+40*a,self.audit.ctypes.data+16*a,
                self.gpu.array.ctypes.data+4*a*FULL)
            if err:raise RuntimeError(('policy',err))
        return decide
    def combat(self,games,w,**kwargs):
        def calls():return sum(l.live.policy_calls() for l in self.lanes)
        before=calls()
        rows,samples=super().combat(games,w,**kwargs)
        assert calls()-before==sum(row['ticks'] for row in rows)
        for game,row,(n,changed) in zip(games,rows,self.audit):
            assert n==row['ticks'] and not changed
            game.routes[-1].update(policy_calls=int(n),mpc_calls=0,mpc_changes=0)
        return rows,samples

def report(rows):
    r=g.report(rows)
    r.pop('per_wave')
    for key in ('mpc_calls','mpc_changes','policy_calls'):
        r[key]=sum(w[key] for row in rows for w in row['waves'])
    assert r['policy_calls']==r['moves']==r['calls'] and r['mpc_calls']==r['mpc_changes']==0
    return r

if __name__=='__main__':build()
