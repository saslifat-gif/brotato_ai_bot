"""Replay recorded sweep and pillar warnings in short trials of frozen actors."""
import json
import numpy as np

from brotato_ai.domain.actions import ACTION_VECTORS
from tools.launch.streamer_shop import RUNS
from tools.launch.streamer_arena import encode,sim
from tools.launch.streamer_parallel import parallel

STEPS=9
SUBSTEPS=5
DIRECTIONS=np.array(list(ACTION_VECTORS.values()))
TIMES=np.arange(STEPS*SUBSTEPS+1)/(SUBSTEPS*sim.HZ)


def xy(o):
    return np.array([o['x'],o['y']])


def geometry(w,t):
    fs=np.array(w['slash_frames'])
    local=np.array([np.interp(t,fs[:,0],v) for v in fs[:,1:].T]).T
    center=local[:,:2]+t[:,None]*xy(w['velocity'])
    cos,sin=np.cos(w['rotation']),np.sin(w['rotation'])
    active=(fs[0,0]<=t)&(t<=fs[-1,0])
    return center,local[:,2:],np.array([[cos,-sin],[sin,cos]]),active


def intersects(data,position):
    center,size,rotation,on=data
    offset=np.maximum(0,np.abs((position-center)@rotation)-size)
    return on & (np.sum(offset**2,axis=-1)<21**2)


def pillar(w):
    return (w.get('shape')=='circle' and w.get('id','').endswith('/pillar_projectile.tscn')
            and w.get('duration',0)>0 and w.get('radius',0)>0)


def end_time(w):
    if pillar(w):
        return w['time_to_activate']+w['duration']
    return w['slash_frames'][-1][0]


def pillar_hit(w,position,times=TIMES):
    start=w['time_to_activate']
    on=(times>=start)&(times<=start+w['duration'])
    # Net between the warning and player origins, fitted on logged collisions.
    centers=xy(w['position'])+times[:,None]*xy(w['velocity'])+[0.,10.]
    return on & (np.sum((position-centers)**2,axis=-1)<(21+w['radius'])**2)


def examples(name,*,contacts=False):
    """Start at the earliest frame in each captured pre-contact interval."""
    m=RUNS/name/'match-001'
    if not (m/'damage.jsonl').exists():
        return
    with (m/'combat.jsonl').open() as f:
        combat=list(map(json.loads,f))
    with (m/'damage.jsonl').open() as stream:
        for damage in map(json.loads,stream):
            if len(damage.get('frames',()))<5:
                continue
            f=damage['frames'][0]
            attacks=[w for w in f['warnings'] if len(w.get('slash_frames',[]))>=2 or pillar(w)]
            if (not attacks and not contacts) or (contacts and damage['wave']<10):
                continue
            past=[x for x in combat if x['wave']==damage['wave'] and x['time']<=f['time']]
            if not past:
                continue
            row=past[-1].copy()
            p=f['player']
            origin=xy(p['position'])
            def local(obj):
                dx,dy=xy(obj['position'])-origin
                vx,vy=xy(obj['velocity'])
                return dict(id=obj['id'],dx=dx,dy=dy,vx=vx,vy=vy,radius=obj['radius'])
            enemies=[dict(local(e),hp=e['health'],hit=e.get('contact_damage') or 1) for e in f['enemies']]
            shots=[local(q) for q in f['projectiles'] if q.get('hostile',True)]
            row.update(x=origin[0],y=origin[1],hp=p['health'],max_hp=p['max_health'],
                       nearby=enemies,enemies=len(enemies),incoming=shots,nearby_materials=[],warnings=0)
            a=encode(row,f['action'],0)
            a[7]=float(damage.get('speed') or a[7])
            # During 375 ms only use already visible enemies and attacks.
            a[12]=0
            yield a,attacks


def sweep_rewards(lib,model,examples,parameters,seed):
    """Each policy sees the same geometry, action noise, and starting builds."""
    rows=np.stack([r for r,_ in examples])
    n=len(rows)
    k=len(parameters)
    # Reuse one initial world per case so that all perturbations share RNG state.
    worlds=np.tile(sim.initialize(lib,rows,seed),(k,1))
    rng=np.random.default_rng(seed)
    dims=rows[:,1:3]
    def positions(obs):
        return (obs[:,:2].reshape(k,n,2)+1)*dims/2
    obs=sim.observe(lib,worlds)
    path=[positions(obs)]
    params=np.asarray(parameters)
    for step in range(STEPS):
        t=step/sim.HZ
        warning=obs[:,732:832].reshape(k,n,10,10)
        for i,(_,attacks) in enumerate(examples):
            data=[]
            for w in attacks:
                if end_time(w)<t:
                    continue
                delay=max(0,w['time_to_activate']-t)
                center=xy(w['position'])+t*xy(w['velocity'])
                data.append([0,*center,0,0,w['width']/dims[i,0],w['height']/dims[i,1],delay/5,0,float(delay==0)])
            if data:
                objects=np.tile(np.asarray(data)[None,:,:],(k,1,1))
                offset=objects[:,:,1:3]
                offset-=path[-1][:,i,None,:]
                index=np.argsort(np.sum(offset**2,axis=2),axis=1)[:,:10]
                offset/=dims[i]
                warning[:,i,:index.shape[1]]=np.take_along_axis(objects,index[:,:,None],axis=1)
        logits=sim.policy_eval(model,obs).reshape(k,n,9)
        # Evaluate only trainable linear coefficients of the existing action head.
        if params.shape[1]==4:
            z=warning[:,:,:4,1:3]
            logits+=np.einsum('knpa,kp->kna',z@DIRECTIONS.T,params)
        else:
            z=warning[:,:,0,1:3]
            logits+=params[:,0,None,None]*(z@DIRECTIONS.T)
            logits+=params[:,1,None,None]*(z@(DIRECTIONS[:,::-1]*[1,-1]).T)
        noise=rng.gumbel(size=(n,9))
        actions=(logits+noise).argmax(-1).astype(np.int32).ravel()
        lib.step_batch(worlds,len(worlds),actions)
        obs=sim.observe(lib,worlds)
        path.append(positions(obs))
    values=sim.results(lib,worlds,STEPS).reshape(k,n,-1)
    path=np.stack(path,axis=2)
    fine=np.arange(len(TIMES))/SUBSTEPS
    lo=np.minimum(fine.astype(int),STEPS-1)
    positions_fine=path[:,:,lo]+np.diff(path,axis=2)[:,:,lo]*(fine-lo)[:,None]
    hit=np.zeros((k,n),bool)
    for j,(_,attacks) in enumerate(examples):
        for w in attacks:
            touches=(pillar_hit(w,positions_fine[:,j]) if pillar(w)
                     else intersects(geometry(w,TIMES),positions_fine[:,j]))
            hit[:,j]|=touches.any(1)
    safe=(values[:,:,3]==0)&~hit
    kills=np.minimum(1,values[:,:,6]/4)
    # Only price dodging a warning in the closing waves. Earlier examples
    # still train the same columns for attack output and pickups.
    late=rows[None,:,0]>=15
    reward=.50*np.where(late,safe,kills)+.40*np.where(late,kills,np.minimum(1,values[:,:,7]/4))
    return np.stack((reward,safe,hit,values[:,:,3]>0,values[:,:,6]),axis=-1)


def split_examples(names):
    """Reserve whole fights, with a bounded batch for the intermission."""
    held,train=[],[]
    count=0
    for name in reversed(names):
        cases=list(examples(name))
        if not cases:
            continue
        if len(held)<2:
            held.append((name,cases))
        else:
            train.append((name,cases))
            count+=len(cases)
            if count>=64:
                break
    return train,held


def fit_grouped(model,lib,names):
    """Fit the existing indicator columns on grouped slashes and moving pillars."""
    slashes=[]
    pillars=[]
    sources=[]
    for name in reversed(names):
        prior=len(slashes)+len(pillars)
        for r,attacks in examples(name):
            if len(pillars)<36 and any(map(pillar,attacks)):
                pillars.append((r,attacks))
            elif len(slashes)<36 and len(attacks)==4 and all('slash_frames' in w for w in attacks):
                slashes.append((r,attacks))
        if len(slashes)+len(pillars)>prior:
            sources.append(name)
        if min(len(slashes),len(pillars))>=36:
            break
    training=slashes+pillars
    if len(training)<8:
        return None
    grid=[[0.]*4]+[[a,b,b,b] for a in (-650,-500,-200,-100,0,100,200,500,650)
                    for b in (-150,-50,0,50,150)]
    samples=np.mean(list(parallel(lambda i:sweep_rewards(lib,model,training,grid,124100+i),
                                  range(5))),axis=0)
    # A run with many pillar contacts cannot crowd out all the slash checks.
    groups=[values.mean(axis=1) for values in (samples[:,:len(slashes)],samples[:,len(slashes):])
            if values.shape[1]]
    scores=np.mean(groups,axis=0)
    best=int(scores[:,0].argmax())
    return dict(params=grid[best],grid=grid,train=sources,examples=len(training),
                slashes=len(slashes),pillars=len(pillars),repeats=5,means=scores.tolist(),best=best)


def fit_sweeps(out,names,lib,source,state,write):
    """Fit a reward for the short attack interval before full-actor comparisons."""
    from tools.launch.streamer_arena import load_candidate,save_candidate
    from v4.practice.runtime import atomic_json
    if sim.actor_columns(lib)!=sim.STREAMER_COLS:
        return None
    train,held=split_examples(names)
    fit=[case for _,cases in train for case in cases][:64]
    test=[case for _,cases in held for case in cases][:64]
    if len(fit)<20 or len(test)<4 or len(held)<2:
        return None
    grid=[(a,b) for a in (0,-10,10,-30,30,-60,60,-100,100) for b in (0,-20,20)]
    state.update(phase='sweeps',sweep_cases=len(fit),sweep_checks=len(test),sweep_trials=0)
    write()
    model=load_candidate(source)
    runs=[]
    for i,result in enumerate(parallel(lambda i:sweep_rewards(lib,model,fit,grid,12541+i),range(8))):
        runs.append(result)
        state.update(sweep_trials=(i+1)*len(fit)*len(grid))
        write()
    scores=np.mean(runs,axis=(0,2))
    winner=grid[int(np.argmax(scores[:,0]))]
    before,after=np.mean(list(parallel(lambda i:sweep_rewards(lib,model,test,[grid[0],winner],583601+i),
                                       range(32))),axis=(0,2))
    passed=winner!=grid[0] and after[0]>before[0]
    record=dict(train=[n for n,_ in train],held_out=[n for n,_ in held],fit_cases=len(fit),
                test_cases=len(test),grid=grid,training=scores.tolist(),winner=winner,
                before=before.tolist(),after=after.tolist(),accepted=bool(passed))
    atomic_json(out/'sweeps.json',record)
    if not passed:
        return None
    branch=out/'sweeps'
    branch.mkdir()
    delta=np.zeros((9,32))
    delta[:,21:23]=winner[0]*DIRECTIONS+winner[1]*(DIRECTIONS[:,::-1]*[1,-1])
    candidate=save_candidate(branch,source,model,delta,sim.STREAMER_COLS)
    candidate['reward_parameters']=dict(seconds=STEPS/sim.HZ,early_kills=.50,early_materials=.40,
                                        late_unhurt=.50,late_kills=.40)
    return candidate
