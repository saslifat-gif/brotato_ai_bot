"""Operator action only. Preflight the launcher's actual pins before and after."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,tempfile,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FILES=['trial-marathon/v4/loud_move.py','loud-live-11/live_rank.py','trial-marathon/loud-pins.json']
def sha(data):return hashlib.sha256(data).hexdigest()
def require(ok,detail):
    if not ok:raise RuntimeError(detail)
def payloads():
    old=[(HERE/'original'/Path(k).name).read_bytes() for k in FILES]
    new=[(HERE/'candidate'/k).read_bytes() for k in FILES]
    require(sha(old[2])=='736fcd59839c3ed3648042d373ca0349ea05e10f4e5f214259341a26f65dfd2a','Wrong original pins')
    pins=json.loads(old[2])
    require(all(sha(data)==pins[Path(k).name] for k,data in zip(FILES,old[:2])),'Original code mismatch')
    pins.update({'loud_move.py':'9840126b4c1cd01cd36327817076c2740ced3808d242ccd0f5448f5a02e65440',
                 'live_rank.py':'daa014f10e8c065e88dee93baccb4236bc128b51deec291414cdf7adb3fefb45'})
    require(json.loads(new[2])==pins,'Unexpected pin changes')
    require(all(sha(data)==pins[Path(k).name] for k,data in zip(FILES,new[:2])),'Candidate code mismatch')
    return {'original':old,'patched':new}
def state(root):
    actual=[(root/k).read_bytes() for k in FILES]
    for name,files in payloads().items():
        if files==actual:return name
    raise RuntimeError('Unknown Loud revision. Refusing to replace files.')
def preflight(root):
    require(sha((root/'trial-marathon/v4/rounded_menu.py').read_bytes())=='bd9d260690634477360044ec6ca6e3ad8a21f1aa9557214fa8672f41d4628b52','Menu changed')
    code="""from pathlib import Path
import sys,json
t=Path.cwd()/'trial-marathon'
sys.path[:0]=list(map(str,[t,t/'src',t.parent]))
from v4.loud_move import pins,Shop
if pins()!=json.loads((t/'loud-pins.json').read_bytes()):raise RuntimeError('Launcher pin mismatch')
Shop()
"""
    subprocess.run([sys.executable,'-B','-c',code],cwd=root,check=True)
def idle():
    cmd=r"""$ErrorActionPreference='Stop'
$busy=Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^Brotato.*\.exe$' -or
    ($_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -match '(_run\.py|_series\.py|v4\.\w+_run|trial-marathon)')
}
if ($busy) { Write-Output 'Close game and stop live controllers before switching.'; exit 1 }"""
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',cmd],check=True)
def replace(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    try:os.replace(f.name,path)
    finally:Path(f.name).unlink(missing_ok=True)
def switch(root,target,verify):
    current=state(root)
    if current==target:raise RuntimeError('Already '+target)
    sets=payloads()
    touched=[]
    try:
        for k,old,new in zip(FILES,sets[current],sets[target]):
            p=root/k
            require(p.read_bytes()==old,'Concurrent edit in '+k)
            replace(p,new);touched.append((p,old,new))
        require(state(root)==target,'Incomplete switch')
        verify(root)
    except BaseException:
        for p,old,new in touched:
            if p.read_bytes()==new:replace(p,old)
        require(state(root)==current,'Inspect interrupted switch')
        raise
def selftest():
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        root=Path(d)
        for k,data in zip(FILES,payloads()['original']):
            p=root/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        switch(root,'patched',lambda r:None)
        switch(root,'original',lambda r:None)
        def fail(r):raise ValueError('simulated verification failure')
        try:switch(root,'patched',fail)
        except ValueError:pass
        require(state(root)=='original','Auto-rollback failure')
        (root/FILES[0]).write_bytes(b'edited')
        try:switch(root,'patched',lambda r:None)
        except RuntimeError:pass
        else:raise RuntimeError('Changed source accepted')
    print('PASS temporary installation, rollback, verification failure and drift checks')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['status','selftest','apply','rollback'])
    parser.add_argument('--between-matches',action='store_true')
    args=parser.parse_args()
    if args.action=='selftest':return selftest()
    print('Loud SMG',state(ROOT))
    preflight(ROOT)
    if args.action=='status':return
    require(args.between_matches,'Live Operator must confirm an idle gap')
    lock=HERE/'operator.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        idle()
        action=args.action
        try:switch(ROOT,{'apply':'patched','rollback':'original'}[action],preflight)
        except BaseException:
            action+=' failed'
            raise
        finally:
            with (HERE/'history.jsonl').open('a') as f:
                print(json.dumps(dict(time=time.time(),action=action,pins=sha((ROOT/FILES[-1]).read_bytes()))),file=f)
        print('Verified',state(ROOT))
    finally:lock.unlink()
if __name__=='__main__':main()
