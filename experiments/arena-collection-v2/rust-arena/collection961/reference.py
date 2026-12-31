"""Bitwise check on the original pure Rust SMG backend, not a roster claim."""
from compile import ROOT,T
import sys,ctypes as C,json
sys.path.insert(0,str(ROOT))
from arena import Wave,opening,schedule,PROFILE,np
api=C.CDLL(str(T/'fork.dll'));P=C.c_void_p;Z=C.c_size_t
for name,args,ret in [('root',[C.c_uint64,P,P,P,Z],P),('dispose',[P],None),
    ('rust_reference',[P,P],C.c_int),('advance',[P,Z,P],C.c_int)]:
    f=getattr(api,name);f.argtypes=args;f.restype=ret
def main():
    states=checked=0
    for seed in range(96130001,96130009):
        b=opening(44,1);s=b['stats'];g,=b['weapons']
        f=g['cooldown_frames'];period=1/PROFILE['rates'].get(str(f),[60/(2.5*f+2)])[0]
        gun=np.array([g['damage'],g['range'],period,max(0,g['crit_chance']),g['crit_damage']],'d')
        plan=np.array(schedule(seed,1,s['number_of_enemies'])[1],'d')
        with Wave(seed,1,**b) as env:
            p=api.root(seed^(1<<48),env.cfg.ctypes.data,gun.ctypes.data,plan.ctypes.data,len(plan))
            assert p
            try:
                y=np.empty(27,'d');out=np.empty((9,27),'d')
                while env.result()['status']==0:
                    assert api.rust_reference(p,out.ctypes.data)==0
                    t=out.copy()
                    assert api.rust_reference(p,out.ctypes.data)==0 and np.array_equal(t,out)
                    # Directions selected before outcomes, never by future gains.
                    a=1+(seed+states)%8
                    for _ in range(10):
                        st=env.step(a)
                        assert api.advance(p,a,y.ctypes.data)==st
                        env.result();assert np.array_equal(y,env._row)
                        checked+=1
                        if st:break
                    assert np.array_equal(out[a],y)
                    states+=1
            finally:api.dispose(p)
    print('Rust reference: identical original summaries for',checked,'ticks,',states,'roots,',states*9,'futures')
if __name__=='__main__':main()
