"""Throughput of warm, independent CPU workers. Offline frozen inference only."""
import os, time, json, hashlib, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

def init(barrier):
    global r,policy,scenario,ready,pins
    import run as r
    r.torch.set_num_threads(1)
    pins=r.check()
    policy=r.loud_move.Movement()
    scenario=r.opening(45,17)
    ready=barrier

def warm():
    with r.Wave(75451000,17,**scenario) as env:
        prev=0
        for _ in range(24):
            prev=int(policy.predict(env.state(),prev)[0])
            env.step(prev)
    ready.wait(75)
    return pins

def batch(seeds):
    results=[]
    for seed in seeds:
        row=r.play(seed,17,scenario,policy)
        results.append((seed,row))
    return os.getpid(),results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,nargs='+',default=[1,2,4,8])
    args=parser.parse_args()
    if args.output.exists() or not all(n in (1,2,4,8) for n in args.workers):
        parser.error('Use a new output file and worker counts 1, 2, 4 or 8')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    ctx=get_context('spawn')
    seeds=list(range(75451001,75451009))
    data=dict(source='offline Rust, CPU inference, wave 17, opening 045',seeds=seeds,
              calibration=hashlib.sha256(Path(__file__).with_name('profile.json').read_bytes()).hexdigest(),runs=[])
    capacity=max(args.workers)
    start=time.perf_counter()
    with ProcessPoolExecutor(capacity,mp_context=ctx,initializer=init,initargs=(ctx.Barrier(capacity),)) as pool:
        futures=[pool.submit(warm) for _ in range(capacity)]
        for f in futures:
            pins=f.result()
            if data.setdefault('model',pins)!=pins:raise RuntimeError('Mixed models')
        data['startup_s']=time.perf_counter()-start
        for n in args.workers:
            begin=time.perf_counter()
            batches=list(pool.map(batch,[seeds[i::n] for i in range(n)]))
            elapsed=time.perf_counter()-begin
            if len(set(pid for pid,_ in batches))!=n:raise RuntimeError('Worker count mismatch')
            rows=sorted(pair for _,group in batches for pair in group)
            if data.setdefault('records',rows)!=rows:raise RuntimeError('Different results with parallel workers')
            steps=sum(row['ticks'] for _,row in rows)
            seconds=sum(row['elapsed'] for _,row in rows)
            result=dict(workers=n,wall_s=elapsed,simulated_s=seconds,movement_calls=steps,
                        steps_per_s=steps/elapsed,aggregate_realtime=seconds/elapsed,
                        per_worker_realtime=seconds/elapsed/n)
            print(result,flush=True)
            data['runs'].append(result)
    with args.output.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)

if __name__=='__main__':main()
