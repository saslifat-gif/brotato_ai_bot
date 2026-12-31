"""Between-match operator gate for the wave 17 specialist. No game inputs."""
import sys,os,datetime,time,shutil,hashlib,json,subprocess,msvcrt
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from loud_audit import TRIAL,require,read,FILE,PROFILE,check_slot,native_count
from v4 import loud_move
import psutil

ACTIVE=TRIAL/'v4/loud_move.py'
STAGED=ACTIVE.with_name('loud_move_w17.py')
PINS=TRIAL/'loud-pins.json'
BACK=D/'rollback'
WEIGHTS=ROOT/'loud-live-11/w17-71241001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def launch_env():
    return dict(os.environ,PYTHONPATH=os.pathsep.join([str(TRIAL/'src'),str(TRIAL)]),PYTHONUTF8='1')
def command(out):
    return [sys.executable,'-B','-u','-m','v4.loud_run','--profile',str(PROFILE),'--output',str(out),
           '--character','character_loud','--difficulty','5','--seed','275','--auto-start']
def safe_gap():
    lock=(TRIAL/'loud.lock').open('a+b')
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    save,=PROFILE.glob('765*/save_v3_0.json');check_slot(save)
    state=read(FILE);profile=read(save)
    require(not read(save.with_name('run_v3_0.json'))['current_run_state']['has_run_state'],'Active run')
    require(native_count(state)==profile['data']['run_started'],'Unreconciled career')
    require(not (TRIAL/('match-%03d'%(native_count(state)+1))).exists(),'Match pending')
    for p in psutil.process_iter(['pid','name']):
        if (p.info['name'] or '').lower() not in ['python.exe','pythonw.exe'] or p.pid==os.getpid():continue
        try:args=p.cmdline()
        except psutil.NoSuchProcess:continue
        require(not any((s.startswith('v4.') and s.endswith('_run')) or s.endswith('_series.py') for s in args),'Another controller')
    return lock
def preflight():
    state=read(FILE)
    require(native_count(state)==44 and state['records'][-1]['match']=='trial-marathon/match-044','Only #045')
    prev=TRIAL/'match-044'
    require(read(prev/'verified.json')['victory']==state['records'][-1]['victory']==False,'Prior result')
    game=psutil.Process(23464);stage=psutil.Process(4132)
    require(Path(game.exe())==PROFILE.parents[1]/'steamapps/common/Brotato/Brotato.exe' and Path(stage.exe())==ROOT/'BrotatoStage.exe','Unexpected process')
    require(game.create_time()<(prev/'opening.json').stat().st_mtime,'Different game')
    require(shutil.disk_usage(TRIAL).free>2**30,'Insufficient disk space')
    require(not (TRIAL/'match-045').exists(),'Attempt already exists')
    return prev
def event(label,model,details):
    payload=dict(time=datetime.datetime.now().astimezone().isoformat(),match_id='trial-marathon/match-045',role='Live Operator',
      source='offline evaluation / between matches',model_version=model,event=label,evidence=details,
      next_action='One authorized isolated attempt; no retry or follow-up match.')
    with (FILE.parent.parent/'events.jsonl').open('a') as fp:print(json.dumps(payload),file=fp)

def atomic(p,content):
    tmp=p.with_suffix(p.suffix+'.w17pending')
    with tmp.open('xb') as f:f.write(content)
    os.replace(tmp,p)
def validate_stage():
    import gzip,torch,numpy as np
    from v4 import loud_move_w17 as staged
    report=read(D/'qualification.json')
    manifest=read(WEIGHTS/'trained.json')
    require(report['qualifies'] and all(report['checks'].values()) and report['weights']==manifest['hashes'],'No approval')
    old=read(BACK/'loud-pins.json')
    require(loud_move.pins()==read(PINS)==old and sha(ACTIVE)==sha(BACK/'loud_move.py'),'Base changed')
    pins=staged.pins()
    pins[ACTIVE.name]=pins.pop(STAGED.name)
    require(set(pins)-set(old)=={'w17-'+s for s in staged.W17_PARTS} and
        all(pins[k]==v for k,v in old.items() if k!=ACTIVE.name),'Unexpected pin changes')
    require(all(staged.style(w)==loud_move.style(w) for w in range(1,21) if w!=17)
        and list(staged.style(17))==report['style'],'Untested profile')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a=loud_move.Movement();b=staged.Movement();shop=staged.Shop()
    require(sum(p.numel() for m in [b.model,b.jepa,b.refiner,*b.pursuit] for p in m.parameters())<=1536521 and
            sum(p.numel() for p in shop.net.parameters())<=1000000,'Parameter budget')
    trained=[torch.load(WEIGHTS/k,map_location='cpu',weights_only=True) for k in staged.W17_PARTS]
    refs=[a.model,a.jepa,a.refiner]
    normal=[{k:p.clone() for k,p in m.state_dict().items()} for m in refs]
    # Reference uses exactly the checkpoint / style evaluated in the offline arm.
    with gzip.open(TRIAL/'match-044/samples.jsonl.gz') as f:
        rows=[s for line in f for s in [json.loads(line)] if s['wave']['number'] in [1,16,17]]
    checks={}
    for wave in (1,16,17,18):
        frames=[s for s in rows if s['wave']['number']==(16 if wave==18 else wave)]
        for module,weights in zip(refs,trained if wave==17 else normal):module.load_state_dict(weights,strict=True)
        if wave==17:a.styles[17]=np.array(report['style'],'d')
        prev=0
        for s in frames:
            if wave==18:s=dict(s,wave=dict(s['wave'],number=18))
            rng=torch.get_rng_state();u=a.predict(s,prev)
            torch.set_rng_state(rng);v=b.predict(s,prev)
            require(u[0]==v[0] and torch.equal(u[2],v[2]),'Mismatch in staged live adapter')
            prev=s['applied']
        checks[wave]=len(frames)
    require(min(checks.values())>0 and checks[17]==48,'Incomplete replay')
    print('Adapter parity, including synthetic return to base policy:',checks,flush=True)
    return pins,checks
def main():
    lock=safe_gap()
    if sys.argv[1:] == ['rollback']:
        require(sha(ACTIVE)==read(D/'approved-pins.json')[ACTIVE.name] and read(PINS)==read(D/'approved-pins.json'),'Check current revision')
        atomic(ACTIVE,(BACK/'loud_move.py').read_bytes());atomic(PINS,(BACK/PINS.name).read_bytes())
        event('Rollback Loud wave 17 specialist',read(PINS),dict(source=str(BACK.relative_to(ROOT))))
        return
    require(sys.argv[1:]==['activate'],'Expected activate or rollback')
    preflight()
    pins,checks=validate_stage()
    if (D/'approved-pins.json').exists():
        require(read(D/'approved-pins.json')==pins,'Approved revision changed')
    else:
        with (D/'approved-pins.json').open('x') as fp:json.dump(pins,fp,indent=2)
    out=TRIAL/'loud-check-045'
    require(not out.exists(),'Preflight folder exists')
    try:
        atomic(ACTIVE,STAGED.read_bytes())
        atomic(PINS,(D/'approved-pins.json').read_bytes())
        subprocess.run(command(out)+['--check'],cwd=TRIAL,env=launch_env(),check=True,timeout=80)
        cfg=read(out/'settings.json')
        require(cfg['weights']==pins and cfg['character']=='character_loud' and cfg['weapon']=='weapon_smg_1'
                and cfg['difficulty']==5 and cfg['settings']['retry_wave']==False,'Wrong preflight')
        event('Promote frozen Loud wave 17 specialist and new movement settings',pins,
            dict(report=(D/'qualification.json').relative_to(ROOT).as_posix(),rollback=BACK.relative_to(ROOT).as_posix(),
                 adapter_frames=checks,offline_wave17='226/256 before, 245/256 style alone, 245/256 combined; no evidence of added clear gain from weights alone'))
    except BaseException:
        atomic(ACTIVE,(BACK/'loud_move.py').read_bytes());atomic(PINS,(BACK/PINS.name).read_bytes())
        event('Loud preflight failed; restored previous adapter and pins',read(PINS),{})
        raise
    print('Preflight complete; no game input.',flush=True)
if __name__=='__main__':main()
