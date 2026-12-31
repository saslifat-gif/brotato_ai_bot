"""Local W&B Bayesian sweep orchestrator. The subprocess owns the GPU and sim."""
import os, sys, subprocess, random, time, json, hashlib, importlib.metadata as md
from pathlib import Path
os.environ.update(WANDB_MODE='offline',WANDB_DISABLE_CODE='true',WANDB_DISABLE_GIT='true',
    WANDB_SILENT='true',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sweeps, wandb

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/flint-wb100-84110001'
ARENA=ROOT.parent/'offline-roster-builds-v1'
N=16
GOAL=100_000_000
SPEC=dict(method='bayes',name='flint100',metric=dict(name='win_rate',goal='maximize'),
          parameters={k:dict(distribution='log_uniform_values' if k.endswith('_lr') else 'uniform',min=a,max=b)
            for k,a,b in [('move_lr',.35e-6,3.2e-6),('shop_lr',1.e-6,14.e-6),
            ('radius',.34,.83),('orbit',3.,13.),('risk',1.7,10.),('lookahead',.24,.70),
            ('defense',-.35,1.8),('tempo',-.25,1.5)]})
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1),encoding='utf8')
    os.replace(tmp,p)
def read(path):return json.loads(path.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
PINS=[ROOT/k for k in ['flint100.py','flint100_worker.py','flint_train.py','flint_trial.py',
      'runs/flint-wb-83110001/locked.json']]+[ARENA/k for k in ['combat_v2.dll','route.dll',
      'turn.dll','gear.py','batch.py','native.py','runs.py','tune.py','route.py','models/loud/trained/trained.json']]
def pins():return {str(f.relative_to(ROOT.parent)):sha(f) for f in PINS}
def check():
    if (OUT/'STOP').exists():raise SystemExit('STOP requested')
    assert pins()==read(OUT/'manifest.json')['pins']
def worker(task):
    check()
    subprocess.run([sys.argv[1],'-B','-u',str(ROOT/'flint100_worker.py'),task],check=True,cwd=ROOT)

def log(name,cfg,metrics,batches=()):
    with wandb.init(project='loud-flint-local',group=OUT.name,name=name,mode='offline',
                    dir=str(OUT),config=cfg,save_code=False,
                    settings=wandb.Settings(x_disable_stats=True,console='off',silent=True)) as run:
        assert run.offline
        for q in batches:
            run.log({'train/'+k:v for k,v in q.items() if isinstance(v,(float,int))})
        run.log(metrics)
        return run.id

def main():
    print('GHOST FLINT | W&B offline | D5 | 100 million decisions across 16 joint training trials')
    print('Fresh validation after each trial; 256 paired test campaigns per model only after selection.')
    save(OUT/'spec.json',SPEC)
    save(OUT/'manifest.json',dict(pins=pins(),goal=GOAL,trials=N,sdk=wandb.__version__,
          sweeps=md.version('sweeps'),mode='offline',rng=84110,
          train_start=84110001,validation=[84210001,84210128],holdout=[84310001,84310256],
          shared_training_seed_stream=True,previous_wave9=read(ROOT/'runs/flint-wb-83110001/locked.json')['config'],
          selection='Full 20-wave validation wins; then mean wave, then earlier trial',
          budget='Active training ticks only. Stop at first complete batch crossing 100M; no padding or validation.'))
    random.seed(84110);np.random.seed(84110)
    runs=[];records=[];total=0;start=time.monotonic()
    for i in range(1,N+1):
        check()
        proposal=sweeps.next_run(SPEC,runs,validate=True)
        if proposal is None:raise RuntimeError('W&B did not propose a trial')
        cfg={k:float(v['value']) for k,v in proposal.config.items()}
        assert all(v['min']<=cfg[k]<=v['max'] for k,v in SPEC['parameters'].items())
        d=OUT/f'trial-{i:02d}';d.mkdir()
        job=dict(config=cfg,trial=i,target=round((GOAL-total)/(N+1-i)),offset=total,last=i==N)
        assert job['target']>0
        save(d/'job.json',job)
        print(f"\nTrial {i:02d}/{N} | {total:,} verified | target +{job['target']:,} | W&B Bayesian proposal",flush=True)
        print(' '.join(f'{k}={v:.4g}' for k,v in cfg.items()),flush=True)
        worker(d.name)
        idx=read(d/'trained-index.json')
        trained=d/idx['checkpoint']/'trained'
        meta=read(trained/'trained.json')
        val=read(d/'validation.json')
        assert meta['hashes']==idx['hashes']==val['hashes']
        assert all(sha(trained/k)==h for k,h in meta['hashes'].items())
        assert not (meta['fallback'] or val['fallback'])
        assert idx['train_steps']==sum(x['steps'] for x in meta['history'])
        assert [x['seed'] for x in val['rows']]==list(range(84210001,84210129))
        assert val['summary']['n']==128
        total+=idx['train_steps']
        metrics=dict(**val['summary'],training_steps=idx['train_steps'],cumulative_training_steps=total,
                     updates=idx['updates'],training_calls_shop=idx['shop_calls'])
        key=log(d.name,cfg,metrics,meta['history'])
        runs.append(sweeps.SweepRun(name=key,config=proposal.config,state=sweeps.RunState.finished,
                                   summary_metrics=metrics))
        records.append(dict(id=key,trial=i,folder=d.name,config=cfg,validation=val['summary'],**idx))
        save(OUT/'trials.json',records)
        best=max(records,key=lambda x:(x['validation']['wins'],x['validation']['mean_wave']))
        elapsed=time.monotonic()-start
        print(f"Trial {i:02d} saved | best T{best['trial']:02d}: {best['validation']['wins']}/128 | "
              f"{total:,} / {GOAL:,} | elapsed {elapsed/60:.1f} min | ETA {max(0,GOAL-total)*elapsed/total/60:.1f} min + final test",flush=True)
    assert total>=GOAL
    save(OUT/'locked.json',best)
    print(f"\nSelection locked: trial {best['trial']} | {total:,} train steps. Independent test vs previous wave-9 winner.")
    worker('test')
    result=read(OUT/'evaluation.json')
    metrics={f'{arm}/{k}':v for arm in ('previous_w9','challenger') for k,v in result[arm].items()}
    key=log('held-out',best['config'],dict(**metrics,paired_p=result['paired_p']))
    save(OUT/'progress.json',dict(phase='done',steps=total,goal=GOAL,seconds=time.monotonic()-start,
             best_trial=best['trial'],test_id=key,evaluation=result))
    print('Complete | offline only | live weights unchanged.')

if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    try:main()
    except BaseException as e:
        save(OUT/'interrupted.json',dict(error=str(e),time=time.time()))
        print('Stopped; no automatic retry.',flush=True)
        raise
