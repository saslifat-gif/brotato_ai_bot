"""Local W&B Sweeps Bayesian controller. No cloud project or live connection."""
from pathlib import Path
import os, json, time, random, subprocess, sys, importlib.metadata as metadata

os.environ.update(WANDB_MODE='offline',WANDB_DISABLE_CODE='true',WANDB_DISABLE_GIT='true',
                  WANDB_SILENT='true',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  OMP_NUM_THREADS='1')
import numpy as np
import sweeps, wandb

HERE=Path(__file__).resolve().parent
OUT=HERE/'runs/flint-wb-83110001'
TRIALS=14
BASE=dict(radius=.51,orbit=4.8,risk=2.4,inertia=1.,lookahead=.49)
SPEC=dict(name='loud-flint-w9',method='bayes',metric=dict(name='survival',goal='maximize'),
          parameters={key:dict(distribution='uniform',min=a,max=b) for key,a,b in [
              ('radius',.30,.94),('orbit',1.5,15.),('risk',.9,12.),
              ('inertia',.2,3.8),('lookahead',.24,.86)]})

def save(name,data):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False),encoding='utf8')
    os.replace(tmp,OUT/name)

def track(name,cfg,metrics):
    with wandb.init(project='loud-flint-local',group=OUT.name,name=name,mode='offline',
                    dir=str(OUT),config=cfg,save_code=False,
                    settings=wandb.Settings(x_disable_stats=True,console='off',silent=True)) as run:
        assert run.offline
        run.log(metrics)
        return run.id

def receive(worker):
    for text in worker.stdout:
        if text.startswith('RESULT '):
            return json.loads(text[7:])
        print(text,end='',flush=True)
    raise RuntimeError(('Scoring process exited',worker.wait()))

def request(worker,op,cfg):
    worker.stdin.write(json.dumps(dict(op=op,config=cfg))+'\n')
    worker.stdin.flush()
    return receive(worker)

def main():
    OUT.mkdir(exist_ok=False)
    np.random.seed(83110)
    random.seed(83110)
    start=time.monotonic()
    save('spec.json',SPEC)
    save('manifest.json',dict(backend=metadata.version('sweeps'),sdk=wandb.__version__,
         mode='offline',trials=TRIALS,random_seed=83110,holdout_seed=83120001,
         selection='Maximize wave 9 survival; break ties by income, then lower damage.'))
    print('\nW&B SWEEPS | local Bayesian search | Ghost Flint D5 | 14 trials, frozen original weights')
    print('Tuning wave 9 only. Final score: 64 fresh paired full campaigns.')
    cmd=[sys.argv[1],'-B','-u',str(HERE/'flint_sweep_worker.py')]
    with subprocess.Popen(cmd,cwd=HERE,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          encoding='utf8',errors='replace') as worker:
        initial=receive(worker)
        save('baseline.json',initial)
        ref=initial['baseline']['metrics']
        print(f"Original guide: wave 9 {ref['clears']}/{ref['n']} ({ref['survival']:.1%})")
        key=track('original',BASE,ref)
        runs=[sweeps.SweepRun(name=key,state=sweeps.RunState.finished,
              config={k:{'value':v} for k,v in BASE.items()},summary_metrics=ref)]
        trials=[]
        for j in range(1,TRIALS+1):
            q=sweeps.next_run(SPEC,runs,validate=True)
            if not q:raise RuntimeError('No proposed configuration')
            cfg={k:float(v['value']) for k,v in q.config.items()}
            data=request(worker,'trial',cfg)
            metrics=data['metrics']
            assert [x['seed'] for x in data['rows']]==[x['seed'] for x in initial['baseline']['rows']]
            key=track(f'trial-{j:02d}',cfg,metrics)
            runs.append(sweeps.SweepRun(name=key,state=sweeps.RunState.finished,
                                        config=q.config,summary_metrics=metrics))
            trials.append(dict(trial=j,id=key,config=cfg,**data))
            save('trials.json',trials)
            print(f"Trial {j:02d}/{TRIALS} | W9 {metrics['clears']}/{metrics['n']} = {metrics['survival']:.1%} | "
                  f"damage {metrics['damage']:.1f} | best {max(t['metrics']['survival'] for t in trials):.1%}",flush=True)
        def rank(t):
            m=t['metrics']
            return m['survival'],m['income'],-m['damage']
        best=max(trials,key=rank)
        save('locked.json',best)
        print('Locked trial',best['trial'],'| checking identical baseline replay and independent campaigns.',flush=True)
        result=request(worker,'test',best['config'])
        assert worker.wait(timeout=30)==0
        save('evaluation.json',result)
        summary={k:result[k] for k in ('original','swept','gained','lost','seed_range')}
        metrics={f'{arm}_{k}':v for arm in ('original','swept') for k,v in result[arm].items() if k!='deaths'}
        test_id=track('fresh-test',best['config'],metrics)
        save('results.json',dict(**summary,test_id=test_id,selected=best['trial'],
              seconds=time.monotonic()-start,config=best['config'],trials=len(trials)))
        for k in ('original','swept'):
            s=result[k]
            print(f"{k.upper()} | wave 9: {s['w9_clears']}/{s['w9_reached']} | full wins: {s['wins']}/64")
        print('Paired wins gained',result['gained'],'lost',result['lost'],'| Local only. No live changes.')

if __name__=='__main__':main()
