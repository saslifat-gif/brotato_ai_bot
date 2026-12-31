"""Fixed single comparison gate: paired seeds, wave 17 only, common gear and task."""
from lab import *
import math
PARENT=r.D
ALT=D/'challenger'
META=read(ALT/'trained/trained.json')
STYLES['mix']=(4,4,26,4,1,.5)
STYLE='mix'
START=71261001
N=256
arms=['champion','style_only','challenger']
def seed_check():
    held=set(range(START,START+N))
    for split in (META['train_seeds'],META['screen_seeds'],read(PARENT/'trained/trained.json')['train_seeds'],
                  range(69352001,69352065),range(68147001,68147033),range(63729001,63729065)):
        assert held.isdisjoint(split)
    for f in (R/'offline-loud-smg-campaign11/trials').glob('*/results.json'):
        q=read(f);assert held.isdisjoint(range(q['start'],q['start']+q['count']))
    assert META['arena_hash']==r.digest(BASE/'combat.dll')
    assert META['parent']=={k:PINS[k] for k in FILES}
    assert META['hashes']=={k:r.digest(ALT/'trained'/k) for k in FILES}

def timing(name,rows):
    # CPU bridge, without game I/O or external safety arbiter.
    m=loud_move.Movement()
    if name!='champion':
        m.styles[17][:]=STYLES[STYLE]
    if name=='challenger':
        for k,part in zip(FILES,[m.model,m.jepa,m.refiner]):
            part.load_state_dict(r.weights(ALT/'trained'/k),strict=True)
    torch.manual_seed(62816)
    elapsed=[];prev=0
    for s in rows:
        start=time.perf_counter_ns()
        a=m.predict(s,prev)[0]
        elapsed.append((time.perf_counter_ns()-start)*1e-6)
        assert a in range(9)
        prev=s['applied']
    return dict(calls=m.steps,p50=median(elapsed[4:]),p95=sorted(elapsed[4:])[int(.95*(len(elapsed)-4))])

@torch.no_grad()
def simulate(name):
    r.D=ALT if name=='challenger' else PARENT
    engine=Lab(128,4,True);out=[]
    try:
        for j in range(2):
            games=[game(seed,44 if seed%2 else 38,STYLE if name!='champion' else 'champion')
                   for seed in range(START+j*128,START+(j+1)*128)]
            assert len(games)==128
            res,_=engine.combat(games,17)
            for g,v in zip(games,res):
                fp=hashlib.sha256(json.dumps([g.battle.opening,list(g.battle.spawns)],sort_keys=True).encode()).hexdigest()
                out.append(dict(record(g,v),scenario=fp))
        assert sum(engine.sizes)==sum(q['ticks'] for q in out)
    finally:
        engine.close()
        r.D=PARENT
    return out

def main():
    seed_check()
    if (D/'qualification.json').exists():raise FileExistsError
    samples=[]
    with gzip.open(R/'trial-marathon/match-044/samples.jsonl.gz') as f:
        samples=[s for line in f for s in [json.loads(line)] if s['wave']['number']==17]
    raw={};metrics={}
    for name in arms:
        latency=timing(name,samples)
        records=raw[name]=simulate(name)
        metrics[name]=dict(all=summary(records),by_build={k:summary([q for q in records if q['source']==k]) for k in (38,44)},cpu_ms=latency)
        print(name,metrics[name],flush=True)
    a,b,c=[raw[k] for k in arms]
    assert all(len(z)==N for z in (a,b,c))
    assert len(set(z['seed'] for z in a))==N
    for group in zip(a,b,c):
        assert len({(z['source'],z['scenario'],z['seed']) for z in group})==1
    def pair(x,y):
        plus=sum(v['clear']>u['clear'] for u,v in zip(x,y))
        minus=sum(v['clear']<u['clear'] for u,v in zip(x,y))
        n=plus+minus
        return dict(gained=plus,lost=minus,tied=N-n,one_sided_p=sum(math.comb(n,k) for k in range(plus,n+1))/2**n)
    paired=pair(a,c)
    ma,mb,mc=[metrics[k] for k in arms]
    checks=dict(significant=paired['one_sided_p']<.05,all_builds=all(mc['by_build'][k]['clears']>=ma['by_build'][k]['clears'] for k in [38,44]),
        less_damage=mc['all']['damage']<ma['all']['damage'],economy=mc['all']['income']>=.85*ma['all']['income'],
        no_clear_style_regression=pair(c,b)['one_sided_p']>=.05,latency=mc['cpu_ms']['p95']<25)
    detail=dict(arena=META['arena_hash'],weights=META['hashes'],n=N,style=STYLES[STYLE],wave=17,
               summary=metrics,paired=paired,vs_style_only=pair(b,c),checks=checks,qualifies=all(checks.values()),
               label='Offline wave-17 timer survival, not game wins; same opening combat stats, generated spawns, external arbiter not simulated.')
    save('held-out-rows.json',raw);save('qualification.json',detail)
    print(paired,checks,detail['vs_style_only'],flush=True)
if __name__=='__main__':main()
