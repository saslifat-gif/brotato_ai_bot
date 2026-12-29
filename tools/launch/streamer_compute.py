"""Paired shop Monte Carlo on hardware GPUs, isolated from the live renderer."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

TILE=2048
DRAWS=128*TILE


def draws(seed,n):
    """Common random numbers for every offer, independent for each device."""
    rng=np.random.default_rng(seed)
    table=np.empty((n,4),np.float32)
    table[:,0]=rng.lognormal(0.,.68,n)
    table[:,1]=rng.uniform(.6,1.,n)
    table[:,2]=rng.uniform(.4,1.3,n)
    table[:,3]=0.
    return table


def mean_reward(params,samples):
    fire,hp,speed,reach,missing,recovery,burst,pressure_scale,economy,interest,finish,_=params
    pressure=samples[:,0]*pressure_scale
    uptime=samples[:,1]
    health=1-np.minimum(1,pressure)
    power=fire*(.85+.25*uptime)
    burden=pressure*np.exp(-hp-1.6*power-1.9*speed-.5*reach)+.24*missing
    left=1-burden+recovery*samples[:,2]
    defense=(left>0).astype(float)-(health>0).astype(float)+np.clip(left,0,1)-health
    return np.mean(.50*((1-finish)*power+finish*(.7*defense+.3*burst))
                   +.40*(power+economy-interest*(1-uptime)))


def hardware(driver,params,seed,n):
    import moderngl
    # The renderer and training processes have separate contexts. Never let
    # Mesa software emulation contend with the native CPU rollouts.
    expected={'radeon':'AMD','nouveau':'NVIDIA'}[driver]
    for index in ([1,0,2] if driver=='nouveau' else [0,1,2]):
        try:
            ctx=moderngl.create_standalone_context(backend='egl',device_index=index,require=430)
        except Exception:
            continue
        renderer=ctx.info['GL_RENDERER']
        if expected in renderer and 'llvmpipe' not in renderer.lower():
            break
        ctx.release()
    else:
        raise RuntimeError('No matching hardware compute device')
    if n%TILE or not 0<len(params)<=65535 or not 0<n//TILE<=65535:
        raise ValueError('Unexpected shop grid')
    samples=draws(seed,n)
    kernel=ctx.compute_shader(Path(__file__).with_name('streamer_shop.comp').read_text())
    offers=ctx.buffer(params.tobytes())
    randoms=ctx.buffer(samples.tobytes())
    results=ctx.buffer(reserve=4*len(params)*(n//TILE))
    for i,buf in enumerate((offers,randoms,results)):
        buf.bind_to_storage_buffer(i)
    start=monotonic()
    kernel.run(len(params),n//TILE)
    means=np.frombuffer(results.read(),np.float32).reshape(len(params),-1).mean(1,dtype=float)
    elapsed=monotonic()-start
    # Verify opening, endgame and intermediate outputs on identical draws.
    check=np.unique([0,len(params)//2,len(params)-1,params[:,10].argmax()])
    errors=[abs(means[i]-mean_reward(params[i],samples)) for i in check]
    if not np.isfinite(means).all() or max(errors)>2e-5:
        raise ValueError('Shop GPU and CPU rewards disagree')
    return dict(renderer=renderer,draws=n,seed=seed,kernel_s=elapsed,
                max_check_error=float(max(errors)),means=means.tolist())


def gpu_targets(params,seed,n=DRAWS):
    """Different Monte Carlo draws per GPU, identical offers on both."""
    if not Path('/dev/dri').is_dir():
        return None,{}
    python=Path(sys.executable) if find_spec('moderngl') else (
        Path.home()/'.local/share/nano-code2video/venv/bin/python')
    if not python.is_file():
        return None,{}
    rows=np.ascontiguousarray(params,dtype=np.float32)
    start=monotonic()
    def launch(pair):
        j,driver=pair
        env=dict(os.environ,MESA_LOADER_DRIVER_OVERRIDE='zink',
                 VK_DRIVER_FILES=f'/usr/share/vulkan/icd.d/{driver}_icd.json')
        try:
            p=subprocess.run([str(python),'-I',__file__,driver,str(seed+j+10000),str(n)],
                             input=rows.tobytes(),capture_output=True,env=env,timeout=12,check=True)
            return json.loads(p.stdout)
        except (OSError,subprocess.SubprocessError,ValueError) as exc:
            print('Shop compute unavailable',driver,type(exc).__name__,flush=True)
            return None
    with ThreadPoolExecutor(2) as executor:
        devices=[r for r in executor.map(launch,enumerate(('radeon','nouveau'))) if r]
    if not devices:
        return None,{}
    ys=np.mean([r.pop('means') for r in devices],axis=0)
    return ys,dict(devices=devices,draws_per_offer=n*len(devices),seconds=monotonic()-start)


if __name__=='__main__':
    driver,seed,n=sys.argv[1:]
    rows=np.frombuffer(sys.stdin.buffer.read(),np.float32).reshape(-1,12)
    print(json.dumps(hardware(driver,rows,int(seed),int(n)),allow_nan=False))
