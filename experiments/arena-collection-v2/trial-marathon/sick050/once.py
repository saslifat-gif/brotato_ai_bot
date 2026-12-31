"""Authorized one-shot native match. Never retry or edit the career save."""
import sys,os,msvcrt,psutil,subprocess,time,ctypes as ct,ctypes.wintypes as wt
from marathon import *
from v4.d5_series import BridgeClient,starting_choice
from audit import commit
from adapter import pins
T=ROOT/'trial-marathon';D=T/'sick050';M=T/'match-050';PREV=T/'match-049'
GAME=PROFILE.parents[1]/'steamapps/common/Brotato'
def check(game=None):
    state=read(FILE)
    save,=PROFILE.glob('765*/save_v3_0.json')
    check_slot(save)
    require(native_count(state)==49 and state['records'][-1]['match']=='trial-marathon/match-049','Not between 049 and 050')
    require(read(save)['data']['run_started']==49 and not read(save.with_name('run_v3_0.json'))['current_run_state']['has_run_state'],'Career changed')
    require(not M.exists() and (T/'stop-loud-after-match').exists(),'Other attempt')
    require(not (D/'attempt-050.json').exists(),'Existing attempt')
    active=[p for p in psutil.process_iter() if p.name().lower()=='brotato.exe']
    if game is None:require(not active,'Another game open')
    else:
        require(len(active)==1 and active[0].pid==game.pid and Path(active[0].exe())==GAME/'Brotato.exe','Unexpected game')
        require(Path(active[0].environ()['APPDATA'])==PROFILE.parent,'Wrong profile')
    for proc in psutil.process_iter(['pid','name']):
        if proc.name().lower() in ('python.exe','pythonw.exe') and proc.pid!=os.getpid():
            try:args=proc.cmdline()
            except psutil.NoSuchProcess:continue
            if any(s.endswith(('evaluate10.py','sickmerge/validation.py','sickforce/check_force.py')) for s in args):
                require(proc.status()==psutil.STATUS_STOPPED,'Validator not paused')
            require(not any((s.startswith('v4.') and s.endswith('_run')) or s.endswith(('_series.py','sick050/run.py','sick049/run.py','sick048/run.py','sicksling/improve.py','sickmtl/pilot.py','sickforce/force.py','sickmerge/train.py','flint047/run.py','flint046/run.py','joint10.py','resume_strike.py','paired_resume.py','blue10.py','flint100_worker.py')) for s in args),'Other controller or training')
    cfg=read(D/'preflight/settings.json')
    require(pins()==cfg['weights']==read(D/'pins.json'),'Pin mismatch')
    require(cfg['weapon']=='weapon_smg_1' and cfg['difficulty']==5 and cfg['character']=='character_sick' and cfg['seed']==280,'Wrong preflight')
    settings=read(save.with_name('settings.json'))['settings']
    require(not settings['retry_wave'] and all(settings[k]==v for k,v in cfg['settings'].items()),'Settings changed')
def show(game):
    u=ct.windll.user32
    h=u.FindWindowW(None,'Brotato');pid=wt.DWORD()
    u.GetWindowThreadProcessId(h,ct.byref(pid));require(h and pid.value==game.pid,'Unexpected window')
    if u.IsIconic(h):u.ShowWindow(h,9)
    u.BringWindowToTop(h);u.SetForegroundWindow(h)
    u.SetWindowPos(h,0,0,0,0,0,3)
    require(u.IsWindowVisible(h) and not u.IsIconic(h),'Game not visible')
    print('Brotato visible; foreground',u.GetForegroundWindow()==h,flush=True)
def main():
    with (T/'loud.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        check()
        import zipfile,hashlib
        package,=(GAME/'mods').glob('*.zip')
        with zipfile.ZipFile(package) as z:
            require(z.read('mods-unpacked/Lifat-BrotatoRLBridge/bridge.gd')==(PREV/'source/bridge.gd').read_bytes(),'Unexpected bridge')
        env={k:v for k,v in os.environ.items() if not k.startswith('BROTATO_')}
        env.update(APPDATA=str(PROFILE.parent),SteamAppId='1942280',SteamGameId='1942280',BROTATO_EVAL_NO_RETRY='1',BROTATO_EVAL_BORDERLESS='0')
        client=BridgeClient()
        client.start()
        try:
            game=subprocess.Popen([str(GAME/'Brotato.exe'),'--enable-mods','--audio-driver','Dummy','--windowed','--resolution','1280x720'],cwd=GAME,env=env)
            print('Isolated evaluation game',game.pid,flush=True)
            t=time.monotonic()+65;last=None
            while time.monotonic()<t:
                s=client.wait_for_state(timeout_sec=45,after_tick=last)
                last=s['tick']
                require(s['phase']!='combat','Unexpected combat')
                if s['scene']=='TitleScreen' and starting_choice(s['ui']['opening'],0):break
            else:raise RuntimeError('No fresh main menu')
            hello=client.last_hello
            require(hello['mod_version']=='0.3.40' and 'evaluation_no_retry_v1' in hello['capabilities'],'No evaluation bridge')
        finally:client.close()
        check(game)
        show(game)
        time.sleep(.4)
        require(ct.windll.user32.GetForegroundWindow()==ct.windll.user32.FindWindowW(None,'Brotato'),'Foreground required')
        with (D/'attempt-050.json').open('x') as f:json.dump(dict(pid=os.getpid(),match=M.name,seed=280,limit=1,retry=False),f)
        print('One fresh native Sick, SMG D5; win or loss stops.',flush=True)
        subprocess.run([sys.executable,'-B','-u','sick050/run.py','--auto-start','--difficulty','5','--character','character_sick','--seed','280','--profile',str(PROFILE),'--output',str(M)],cwd=T,check=True)
        time.sleep(3)
        require(pins()==read(M/'settings.json')['weights'],'Pins changed')
        result=commit(M)
        print('Stopped after verification:',result['wave'],result['victory'],flush=True)
if __name__=='__main__':main()
