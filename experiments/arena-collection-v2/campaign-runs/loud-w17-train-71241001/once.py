"""A single isolated Loud #045. No loops, retry, game restart, or broadcasting."""
from wave17_operator import *
from loud_series import status
from loud_audit import commit
from v4.d5_series import title

M=TRIAL/'match-045'
def phase(name,**extra):
    status(phase=name,match=M.name,danger=5,character='character_loud',weapon='weapon_smg_1',
           on_win='stop',on_loss='stop',**extra)

def main():
    lock=safe_gap()
    prior=preflight()
    cfg=read(TRIAL/'loud-check-045/settings.json')
    approved=read(D/'approved-pins.json')
    require(loud_move.pins()==read(PINS)==cfg['weights']==approved,'Pin mismatch')
    require(read(D/'qualification.json')['qualifies'] and cfg['seed']==275 and cfg['difficulty']==5
            and cfg['weapon']=='weapon_smg_1' and cfg['character']=='character_loud','Preflight mismatch')
    save,=PROFILE.glob('765*/save_v3_0.json')
    settings=read(save.with_name('settings.json'))['settings']
    require(all(settings[k]==v for k,v in cfg['settings'].items()) and settings['retry_wave']==False,'Settings changed')
    require((TRIAL/'stop-loud-after-match').is_file(),'Keep series paused')
    with (D/'attempt-045.json').open('x') as f:
        json.dump(dict(match=M.name,seed=275,retry=False,limit=1,pid=os.getpid()),f)
    phase('opening')
    os.chdir(TRIAL)
    title(prior,timeout=55,require_borderless=False)
    preflight()
    phase('playing')
    subprocess.run(command(M),cwd=TRIAL,env=launch_env(),check=True)
    phase('checking')
    time.sleep(3)
    require(read(M/'settings.json')['weights']==approved,'Controller changed')
    result=commit(M)
    phase('verified_win' if result['victory'] else 'verified_loss',wave=result['wave'])
    print('Single attempt finished; stopped.',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        if (D/'attempt-045.json').exists() and read(D/'attempt-045.json')['pid']==os.getpid():
            phase('stopped_for_review',error=str(exc))
            event('Single Loud attempt stopped for review; no retry',read(PINS),dict(error=type(exc).__name__))
        raise
