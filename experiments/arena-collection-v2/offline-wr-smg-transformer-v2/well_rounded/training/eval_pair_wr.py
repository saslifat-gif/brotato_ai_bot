"""Run the untouched and Windows-fitted predictors on the same 128 seeds."""
from pathlib import Path
import subprocess,sys,os
HERE=Path(__file__).resolve().parent
D=HERE/'rollouts'
FIRST=2320001
def batch(arm):
    D.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for j in range(4):
        name=arm+str(j)
        out=D/name
        model='base' if arm=='before' else str(D/'round-1')
        with (D/(name+'.log')).open('w') as stream:
            jobs.append(subprocess.Popen([sys.executable,'-u',str(HERE/'collect.py'),str(out),str(FIRST+j*32),'32',model,'test'],stdout=stream,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in jobs]
    if any(codes):raise RuntimeError(codes)
if __name__=='__main__':batch(sys.argv[1])
