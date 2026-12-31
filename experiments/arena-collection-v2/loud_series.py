"""One native Loud match at a time. Repeat only after a verified loss."""
from loud_audit import *
from v4.d5_series import title
from v4.loud_move import pins
import subprocess,time,msvcrt,traceback,shutil
CHAR='character_loud'
def status(**data):
    temp=TRIAL/'loud-state.pending'
    temp.write_text(json.dumps(dict(pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**data),indent=2))
    os.replace(temp,TRIAL/'loud-state.json')
def series():
    import psutil
    lock=(TRIAL/'loud.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    os.chdir(TRIAL)
    game,stage=map(psutil.Process,map(int,sys.argv[1:3]))
    require(Path(game.exe())==PROFILE.parents[1]/'steamapps/common/Brotato/Brotato.exe'
            and Path(stage.exe())==ROOT/'BrotatoStage.exe','Wrong game or Stage')
    expected=int(sys.argv[3])
    require(pins()==read(TRIAL/'loud-pins.json'),'Loud model changed')
    if native_count(read(FILE))<expected:
        queue=read(TRIAL/'bull-state.json')
        owner=psutil.Process(queue['pid'])
        require(queue['match']==f'match-{expected:03d}' and
                any(Path(s).name=='bull_series.py' for s in owner.cmdline()),'Unexpected current controller')
        status(phase='waiting_for_result',match=queue['match'],following=f'match-{expected+1:03d}',
               character=CHAR,weapon='weapon_smg_1',danger=5,on_win='stop',on_loss='new_loud')
        owner.wait()
    while True:
        state=read(FILE)
        if (TRIAL/'stop-loud-after-match').exists() or not game.is_running() or not stage.is_running():
            status(phase='paused_between_matches')
            return
        save,=PROFILE.glob('765*/save_v3_0.json')
        check_slot(save)
        profile=read(save)
        count=native_count(state)
        require(count==expected,'Waiting for verified native result or another run started')
        prev=TRIAL/('match-%03d'%count)
        require(state['records'][-1]['match']=='trial-marathon/'+prev.name and read(prev/'verified.json')['victory']==state['records'][-1]['victory'],'Prior result')
        require(profile['data']['run_started']==count and not read(save.with_name('run_v3_0.json'))['current_run_state']['has_run_state'],'Unreconciled game')
        zone,=[z for c in profile['difficulties_unlocked'] if c['character_id']==CHAR for z in c['zones_difficulty_info'] if z['zone_id']==0]
        d=5
        require(zone['max_selectable_difficulty']>=d and pins()==read(TRIAL/'loud-pins.json'),'Unlock or checkpoint mismatch')
        m=TRIAL/('match-%03d'%(count+1))
        require(not m.exists() and shutil.disk_usage(TRIAL).free>1024**3,'Check folder or disk')
        status(phase='opening',match=m.name,danger=d)
        title(prev,timeout=55,require_borderless=False)
        if (TRIAL/'stop-loud-after-match').exists() or not game.is_running() or not stage.is_running():
            status(phase='paused_between_matches')
            return
        status(phase='playing',match=m.name,danger=d,character=CHAR,weapon='weapon_smg_1',on_win='stop',on_loss='new_loud')
        subprocess.run([sys.executable,'-u','-m','v4.loud_run','--profile',str(PROFILE),'--output',m.name,'--character',CHAR,'--difficulty',str(d),'--seed',str(231+count),'--auto-start'],check=True)
        status(phase='checking',match=m.name,danger=d)
        time.sleep(3)
        result=commit(m)
        if result['victory']:
            status(phase='verified_win',match=m.name,danger=d)
            return
        expected+=1
        time.sleep(4)
if __name__=='__main__':
    try:series()
    except Exception as e:
        status(phase='stopped_for_review',error=str(e))
        raise
