"""Authorized one-shot native match. Never retry or edit the career save."""
import sys,os,msvcrt,psutil,subprocess,time,ctypes as ct,ctypes.wintypes as wt
from marathon import *
from v4.d5_series import title
from audit import commit
from adapter import pins
T=ROOT/'trial-marathon';D=T/'flint046';M=T/'match-046';PREV=T/'match-045'
def check():
    state=read(FILE)
    save,=PROFILE.glob('765*/save_v3_0.json')
    check_slot(save)
    require(native_count(state)==45 and state['records'][-1]['match']=='trial-marathon/match-045','Not between 045 and 046')
    require(read(save)['data']['run_started']==45 and not read(save.with_name('run_v3_0.json'))['current_run_state']['has_run_state'],'Career changed')
    require(not M.exists() and (T/'stop-loud-after-match').exists(),'Other attempt')
    p=psutil.Process(23464)
    require(Path(p.exe())==PROFILE.parents[1]/'steamapps/common/Brotato/Brotato.exe' and p.create_time()<(PREV/'opening.json').stat().st_mtime,'Wrong game')
    for proc in psutil.process_iter(['pid','name']):
        if proc.name().lower() in ('python.exe','pythonw.exe') and proc.pid!=os.getpid():
            try:args=proc.cmdline()
            except psutil.NoSuchProcess:continue
            require(not any((s.startswith('v4.') and s.endswith('_run')) or s.endswith(('_series.py','flint046/run.py','blue10.py','flint100_worker.py')) for s in args),'Other controller or training')
    cfg=read(D/'preflight/settings.json')
    require(pins()==cfg['weights']==read(D/'pins.json'),'Pin mismatch')
    require(cfg['weapon']=='weapon_ghost_flint_1' and cfg['difficulty']==5 and cfg['character']=='character_loud' and cfg['seed']==276,'Wrong preflight')
    settings=read(save.with_name('settings.json'))['settings']
    require(not settings['retry_wave'] and all(settings[k]==v for k,v in cfg['settings'].items()),'Settings changed')
def show():
    u=ct.windll.user32
    h=u.FindWindowW(None,'Brotato');pid=wt.DWORD()
    u.GetWindowThreadProcessId(h,ct.byref(pid));require(h and pid.value==23464,'Unexpected window')
    if u.IsIconic(h):u.ShowWindow(h,9)
    u.BringWindowToTop(h);u.SetForegroundWindow(h)
    u.SetWindowPos(h,0,0,0,0,0,3)
    require(u.IsWindowVisible(h) and not u.IsIconic(h),'Game not visible')
    print('Brotato visible; foreground',u.GetForegroundWindow()==h,flush=True)
def main():
    with (T/'loud.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        check()
        show()
        title(PREV,timeout=50,require_borderless=False)
        check()
        show()
        with (D/'attempt-046.json').open('x') as f:json.dump(dict(pid=os.getpid(),match=M.name,seed=276,limit=1,retry=False),f)
        print('One fresh native Loud, Ghost Flint D5; win or loss stops.',flush=True)
        subprocess.run([sys.executable,'-B','-u','flint046/run.py','--auto-start','--difficulty','5','--character','character_loud','--seed','276','--profile',str(PROFILE),'--output',str(M)],cwd=T,check=True)
        time.sleep(3)
        require(pins()==read(M/'settings.json')['weights'],'Pins changed')
        result=commit(M)
        print('Stopped after verification:',result['wave'],result['victory'],flush=True)
if __name__=='__main__':main()
