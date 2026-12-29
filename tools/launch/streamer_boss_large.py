"""Run the frozen Boss Lab predictor alongside the wave-20 training actor."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from tools.launch.streamer_boss_train import FinalPool, boss_basis
from tools.launch.streamer_arena import collect, load_candidate, sim
from tools.launch.streamer_campaign import duration, encounter, opening
from tools.launch.streamer_campaign_train import CONTEXT
from v4.live_storage import require_arena_space
from v4.practice.runtime import atomic_json, digest

LAB_COMMIT = '17e8adc9d3c9552960cfcfb4226852b0ad5d4094'
WEIGHTS = '92f9e54d166645a4cc7323b51161baa80baaae9a39770c2de70da6868df9ea5e'
ENV = 'fcda91116ff3248a048481c4e60c0dfae5568daaa4d3489c47ae06802ad4bf4b'
TICKS = duration(20)*sim.HZ


def once(source, anchor, replacement):
    if source.count(anchor)!=1:
        raise ValueError(f'Check the campaign interface near {anchor!r}')
    return source.replace(anchor,replacement)


def library(lab,out,*,live=False):
    """Build a private batch adapter without importing the demo encounters.

    Keep the current arena's movement, hit scoring, spawns, detailed weapons,
    level and equipment. Both arms use the same compiled code and draw order.
    """
    if digest(lab/'env.c')!=ENV:
        raise ValueError('Expected Boss Lab env.c at '+LAB_COMMIT)
    env=(lab/'env.c').read_text()
    features=env[env.index('static void features('):env.index('// Branch from a copy')]
    demo=env.split('float *weights=e->weights;',1)[1].split('e->entry=entry;',1)[0]
    src=Path('native/bull_continuous.c').read_text()
    # Mirror Boss Lab's pre-softmax penalty without changing the normal
    # trainer, adding a global cost pointer, or changing the random stream.
    signature='static inline int sample_action(World *w,const float *weights)'
    src=once(src,signature,
             'static inline int forecast_action(World *w,const float *weights,const float *cost)')
    src=once(src,'z[a]=v; top=fmaxf(top,v);',
             'if(cost)v-=cost[a]; z[a]=v; top=fmaxf(top,v);')
    src=once(src,'static void measure(',signature+
             '{return forecast_action(w,weights,NULL);}\nstatic void measure(')
    # Split campaign_train at its tick loop. Reuse the native setup and
    # per-tick birth code verbatim, then gather active rows for one MLP call.
    start=src.index('void campaign_train(')
    loop=src.index('        for(int t=0;t<ticks && w->hp',start)
    init=src[start:loop].replace('void campaign_train(', 'void lab_start(')
    births=src[src.index('            w->spawn=arrivals[2*t]',loop):
               src.index('            advance(w,sample_action',loop)]
    src+='\nvoid lab_demo_head(float *weights){'+demo+'}\n'+features+'\n'+init+'    }\n}\n'
    src+="""
int lab_inputs(World *worlds,int n,const World *entries,const float *arrivals,
               int ticks,int t,int *index,float *x,int forecast){
    int count=0;
    for(int i=0;i<n;i++,arrivals+=2*ticks){
        World *w=worlds+i;
        if(w->hp<=0 || w->finished)continue;
        Campaign *d=&w->detail;
""" + births + """
        if(forecast)features(w,x+216*count);
        index[count++]=i;
    }
    return count;
}
void lab_move(World *worlds,int count,const int *index,const float *weights,
              const float *cost,int forecast){
    for(int i=0;i<count;i++){
        World *w=worlds+index[i];
        int a=forecast_action(w,weights,forecast?cost+9*i:NULL);
        advance(w,a);
    }
}
"""
    if live:
        # Take the logits before the random draw. Live inference samples
        # only once, after adding the learned contact cost.
        body=src.index('    Reachable near;',src.index('static inline int forecast_action('))
        scores=src[body:src.index('    float sum=0;',body)]
        src+='\n#include "streamer_live.h"\n'
        src+='void lab_live(const float *frame,int n,const float *weights,float *x,float *z){\n'
        src+='World world={0},*w=&world; read_frame(w,frame,n); features(w,x);\n'
        src+='const float *cost=NULL; float f[F],top=-1e30f;\n'+scores+'}\n'
    (out/'batch.c').write_text(src)
    subprocess.run([sys.executable,'-m','ziglang','cc','-O3','-march=native','-ffast-math',
                    '-DSTREAMER','-I','native','-shared','-fPIC',str(out/'batch.c'),
                    '-o',str(out/'batch.so'),'-lm'],check=True)
    lib=sim.load(out/'batch.so')
    f,b,i32=(np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
             for d in (np.float32,np.uint8,np.int32))
    i=ct.c_int
    lib.lab_demo_head.argtypes=[f]
    lib.lab_demo_head.restype=None
    lib.lab_start.argtypes=lib.campaign_train.argtypes
    lib.lab_start.restype=None
    lib.lab_inputs.argtypes=[b,i,b,f,i,i,i32,f,i]
    lib.lab_inputs.restype=i
    lib.lab_move.argtypes=[b,i,i32,f,f,i]
    lib.lab_move.restype=None
    return lib


def predictor(lab):
    if digest(lab/'large.pt')!=WEIGHTS:
        raise ValueError('Expected Boss Lab large.pt at '+LAB_COMMIT)
    net=nn.Sequential(nn.Linear(216,1024),nn.ReLU(),nn.Linear(1024,1024),nn.ReLU(),
                      nn.Linear(1024,256),nn.ReLU(),nn.Linear(256,9))
    net.load_state_dict(torch.load(lab/'large.pt',map_location='cpu',weights_only=True))
    return net.eval()


def frozen_actor(session,run,state):
    """Restore the compact actor for the requested update."""
    lib=sim.load(session/'continuous.so')
    model=load_candidate(run['source'])
    rows=collect(run['training_games'],5,only_wave=20)[0]
    prior,fit=sim.distill(lib,rows,model,separate_paths=True,context=CONTEXT)
    if fit!=run['fit'] or not np.all(rows[:,0]==20):
        raise ValueError('Could not reproduce the wave 20 actor fit')
    delta=np.einsum('j,jkl->kl',state['best_theta'],boss_basis())
    actor=np.ascontiguousarray(prior+delta,np.float32)
    if actor.shape!=(9,35) or not np.isfinite(actor).all():
        raise ArithmeticError('Invalid compact movement head')
    return actor


def opening_batch(lib,pool,n,seed):
    """Balance both loadouts and both recorded boss distances independently."""
    combos=[(b,p) for b in range(len(pool.builds)) for p in range(len(pool.bosses))]
    if n<2*len(pool.builds) or n%len(combos):
        raise ValueError('Need an equal number of episodes in each build and distance group')
    groups=combos*(n//len(combos))
    Random(seed).shuffle(groups)
    builds=[pool.builds[b] for b,p in groups]
    rows,opts=zip(*(opening(b,20,roll_crit=True) for b in builds))
    wave_seed=(seed+20*0x9e3779b9)%2**32
    entries=np.stack([encounter(rows[i],pool.bosses[p],Random(wave_seed+i))
                      for i,(b,p) in enumerate(groups)])
    attrs=np.asarray([b.attributes() for b in builds],np.float32)
    arrivals=np.stack([pool.table]*n)
    for i,b in enumerate(builds):
        arrivals[i,:,0]*=max(.1,1+.01*b.stats['number_of_enemies'])
    if (attrs.shape!=(n,16) or arrivals.shape!=(n,TICKS,2) or
            not np.all(entries[:,0]==20) or not np.all(entries[:,13]==2)):
        raise ValueError('Invalid inputs for a direct two-boss fight')
    worlds=sim.initialize(lib,np.stack(rows),wave_seed)
    lib.campaign_start(worlds,n,np.asarray(opts,np.float32))
    return groups,worlds,sim.initialize(lib,entries,wave_seed),attrs,arrivals


@torch.inference_mode()
def run_arm(lib,actor,batch,net):
    groups,initial,entries,attrs,arrivals=batch
    worlds=initial.copy()
    n=len(groups)
    scratch=np.empty((n,14),np.float32)
    lib.lab_start(worlds,n,entries,attrs,arrivals,actor,TICKS,scratch)
    index=np.empty(n,np.int32)
    x=np.empty((n,216),np.float32)
    cost=np.zeros((n,9),np.float32)
    forecast=int(net is not None)
    start=time.monotonic()
    for t in range(TICKS):
        count=lib.lab_inputs(worlds,n,entries,arrivals,TICKS,t,index,x,forecast)
        if not count:
            break
        if forecast:
            cost=net(torch.from_numpy(x[:count])).sigmoid_().mul_(12.).numpy()
            if not np.isfinite(cost).all():
                raise ArithmeticError('Nonfinite risk penalty')
        lib.lab_move(worlds,count,index,actor,cost,forecast)
        if t%480==479:
            print('large' if forecast else 'control',t+1,'ticks',count,'active',
                  round(time.monotonic()-start,1),'s',flush=True)
    result=sim.results(lib,worlds,TICKS)
    end=np.empty((n,4),np.float32)
    loss=np.empty((n,11),np.float32)
    lib.campaign_result(worlds,n,end)
    lib.damage_sources(worlds,n,loss)
    if (not np.isfinite(result).all() or not np.allclose(loss.sum(axis=1),result[:,3])
            or np.any((end[:,3]>0)&((end[:,1]!=0)|(result[:,1]!=1)))
            or np.any((result[:,1]>0)&(end[:,3]==0)&(result[:,8]!=duration(20)))):
        raise ArithmeticError('Wave 20 damage or completion mismatch')
    return dict(clear=result[:,1],both=end[:,3],timer=result[:,1]-end[:,3],seconds=result[:,8],
                hp_lost=result[:,3],hits=result[:,20],contacts=result[:,21],kills=result[:,6],
                warning_loss=loss[:,10],projectile_loss=loss[:,9],boss_body_loss=loss[:,8],
                bosses_left=end[:,1],boss_hp_left=end[:,2])


def compare(base,large,mask):
    def totals(data):
        r={k:v[mask].astype(float) for k,v in data.items()}
        return dict(n=len(r['clear']),clears=int(r['clear'].sum()),boss_finishes=int(r['both'].sum()),
                    timer_clears=int(r['timer'].sum()),hits_per_minute=60*r['hits'].sum()/r['seconds'].sum(),
                    means={k:float(v.mean()) for k,v in r.items()})
    d=(large['clear'][mask]-base['clear'][mask]).astype(float)
    return dict(control=totals(base),large=totals(large),gained=int((d>0).sum()),
                lost=int((d<0).sum()),delta_pp=100*d.mean(),
                paired_95_margin_pp=196*d.std(ddof=1)/np.sqrt(len(d)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('session',type=Path,help='Wave 20 directory containing run.json')
    cli.add_argument('lab',type=Path,help='Directory containing the pinned env.c and large.pt')
    cli.add_argument('out',type=Path)
    cli.add_argument('--n',type=int,default=512)
    cli.add_argument('--seed',type=int,default=12292026)
    cli.add_argument('--threads',type=int,default=2)
    head=cli.add_mutually_exclusive_group()
    head.add_argument('--lab-head',action='store_true',
                      help='Use the GitHub example movement weights on the same recorded builds')
    head.add_argument('--update',type=int,help='Pin a specific training update for repeatability')
    args=cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(args.threads)
    run=json.loads((args.session/'run.json').read_bytes())
    state=json.loads((args.session/'progress.json').read_bytes())
    if run['training_waves']!=[20] or run['arena']!=digest(args.session/'continuous.so'):
        cli.error('Expected an intact wave 20 run')
    if args.update is not None:
        if not 1<=args.update<=state['updates']:
            cli.error('The requested movement update is unavailable')
        with (args.session/'training.jsonl').open() as f:
            row=json.loads(next(line for i,line in enumerate(f,1) if i==args.update))
        if row['update']!=args.update or row['wave']!=20:
            cli.error('Training journal and update disagree')
        state=dict(best_block=dict(update=args.update),best_theta=row['theta'])
    if not args.lab_head and 'best_block' not in state:
        cli.error('No completed block available for the arena actor')
    out=args.out
    require_arena_space(out)
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(wave=20,seed=args.seed,n=args.n,lab_commit=LAB_COMMIT,model_sha256=WEIGHTS,
              penalty=12,update=state.get('best_block',{}).get('update'),theta=state.get('best_theta'),
              actor_source=run['source']['sha256'],builds=run['builds'],boss_pairs=run['boss_pairs'],
              arena=run['arena'],threads=args.threads)
    net=predictor(args.lab)
    lib=library(args.lab,out)
    if args.lab_head:
        actor=np.zeros((9,35),np.float32)
        lib.lab_demo_head(actor)
        meta.update(actor_source='boss_lab_demo',theta=None,update=None)
    else:
        actor=frozen_actor(args.session,run,state)
    np.save(out/'actor.npy',actor)
    meta.update(actor_sha256=digest(out/'actor.npy'),adapter_sha256=digest(out/'batch.c'))
    atomic_json(out/'config.json',meta)
    pool=FinalPool(run['training_games'])
    if (json.loads(json.dumps(pool.bosses))!=run['boss_pairs'] or
            [dict(hp=b.stats['max_hp'],armor=b.stats['armor'],cash=b.cash,bank=b.bank,
                  weapons=b.weapons,level=b.level) for b in pool.builds]!=run['builds']):
        raise ValueError('Opening measurements differ from the recorded fit')
    batch=opening_batch(lib,pool,args.n,args.seed)
    groups=np.array(batch[0])
    print('Frozen actor',meta['update'] or meta['actor_source'],args.n,'paired wave 20 starts',flush=True)
    base=run_arm(lib,actor,batch,None)
    np.savez(out/'control.npz',groups=groups,**base)
    print('control',int(base['clear'].sum()),'clears,',int(base['both'].sum()),'boss finishes',flush=True)
    large=run_arm(lib,actor,batch,net)
    np.savez(out/'large.npz',groups=groups,**large)
    data=dict(all=compare(base,large,groups[:,0]>=0),
              by_build=[compare(base,large,groups[:,0]==b) for b in range(len(pool.builds))])
    atomic_json(out/'comparison.json',data)
    print(json.dumps(data['all']),flush=True)


if __name__=='__main__':
    main()
