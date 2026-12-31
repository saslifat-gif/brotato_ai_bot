"""Single offline Sick + SMG pipeline. Each stage runs once; no automatic retries."""
import sys,os,subprocess as sp,json,time,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
root=D.parent
out=root/'runs/smg-study-96710001'
fit=root/'runs/smg-fit-96810001'
train=root/'runs/smg-heads-96910001'
evaluation=root/'runs/smg-eval-97010001'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def main():
    assert Path.cwd()==D and not any(p.exists() for p in (fit,train,evaluation))
    out.mkdir(exist_ok=False)
    files={p.name:sha(p) for p in D.glob('*.py')}
    (out/'plan.json').write_text(json.dumps(dict(sources=files,profile='isolated',difficulty=5,
        character='sick',weapon='smg',training=[96810001,96810081],validation=[97010001,97010256],test=[97110001,97111000],
        no_live=True,mpc=False,fallback=False,wandb='offline',rank='wins, mean wave, lower damage/min, earlier candidate'),indent=2))
    def stage(name,*args,wait=True):
        assert files=={p.name:sha(p) for p in D.glob('*.py')}
        if (out/'STOP').exists():raise SystemExit('Stop before '+name)
        p=sp.Popen([sys.executable,'-B','-u',name+'.py',*args],cwd=D,stdin=sp.DEVNULL)
        print(time.ctime(),name,*args,'PID',p.pid,flush=True)
        if not wait:return p
        if p.wait():raise RuntimeError((name,p.returncode))
    print('SICK / SMG ONLY | offline D5 | matched economics and risk | no live deployment',flush=True)
    stage('data')
    assert (fit/'complete.json').exists()
    stage('learn','--preflight')
    stage('learn','--train')
    assert get(train/'complete.json')['optimizations']>0
    stage('sanity')
    val=stage('validate_heads',wait=False)
    while not (evaluation/'protocol.json').is_file():
        if val.poll()!=None:raise RuntimeError(('protocol',val.returncode))
        time.sleep(.5)
    wb=root/'target/wb-sweep/Scripts/python.exe'
    with (evaluation/'observer.log').open('xb') as f:
        observer=sp.Popen([str(wb),'-B','-u','track.py',str(val.pid)],stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT)
        print('Local W&B observer PID',observer.pid,flush=True)
        if val.wait():raise RuntimeError(('validation',val.returncode))
        if observer.wait(timeout=100):raise RuntimeError(('offline observer',observer.returncode))
    stage('evidence')
    (out/'complete.json').write_text(json.dumps(dict(final=sha(evaluation/'final.json'),selection=sha(evaluation/'selected.json'),
        wandb=get(evaluation/'observer.json'),mpc=False,fallback=False)))
    print('Complete, offline only. No promotion or game launch.',flush=True)
if __name__=='__main__':main()
