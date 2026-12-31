"""Local W&B observer. Only aggregate numeric data. Never logs a checkpoint."""
import os,time,sys,json
from pathlib import Path
os.environ.update(WANDB_MODE='offline',WANDB_DISABLE_CODE='true',WANDB_DISABLE_GIT='true',
                  WANDB_SILENT='true',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import psutil,wandb
root=Path(__file__).resolve().parents[1]/'runs'
train=root/'collection-heads-96320001'
run=root/'collection-eval-96410001'
pid=int(sys.argv[1])
def get(f):return json.loads(f.read_bytes())
def flat(d,prefix=''):
    out={}
    for k,v in d.items():
        if isinstance(v,(float,int)):out[prefix+k]=v
        if isinstance(v,dict):out.update(flat(v,prefix+k+'/'))
    return out
with wandb.init(project='collection-d5-local',mode='offline',dir=str(run),save_code=False,
                config=dict(seed_validation=96410001,seed_test=96510001,n_validation=256,n_test=1000,characters=9,offline=True)) as w:
    assert w.settings.mode=='offline'
    (run/'observer.json').write_text(json.dumps(dict(pid=os.getpid(),run=w.id,mode='offline')))
    print('offline run',w.id,flush=True)
    for key,q in get(train/'diagnosis.json')['metrics'].items():w.log(flat(q,'fit/'+key+'/'))
    for q in get(train/'complete.json')['models']:
        for loss in q['loss']:w.log(flat(loss,q['arm']+'/training/'))
    used={}
    while True:
        for split in ['validation','final']:
            for p in sorted((run/split).glob('*/*.json')):
                if p.name not in ('progress.json','result.json'):continue
                if used.get(p)==p.stat().st_mtime_ns:continue
                stamp=p.stat().st_mtime_ns
                z=get(p);tag=split+'/'+p.parent.name+'/'
                if p.name=='result.json':
                    w.log(flat(z['audit'],tag+'audit/'))
                    w.log(flat(z['by_character'],tag+'character/'))
                else:
                    w.log(flat(z,tag));print(tag,z['n'],z['wins'],flush=True)
                used[p]=stamp
        if (run/'final.json').exists():
            q=get(run/'final.json')
            w.log(flat(q['paired']['all_starts'],'paired/'))
            w.summary['locked_selection']=q['selected']
            print('finished',flush=True)
            break
        if not psutil.pid_exists(pid):raise SystemExit('Validator ended before final result')
        time.sleep(4)
