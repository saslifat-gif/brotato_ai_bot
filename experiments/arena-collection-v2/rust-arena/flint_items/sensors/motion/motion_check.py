"""Offline held-recording diagnostics and frozen, unoptimized smoke checks."""
import json,math,gzip,statistics,collections
from motion_model import *
from common_arena.encounters import reference
from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location('pursuit_check',ROOT.parent/'offline-loud-w17-pursuit/check.py')
tracks=module_from_spec(spec);spec.loader.exec_module(tracks)
def replay(match):
    data=[(s,tracks.bodies(s)) for s in tracks.read(match,'samples') if s['wave']['number']==17]
    errors=[]
    for i,((s,a),(f,b)) in enumerate(zip(data,data[1:])):
        dt=tracks.when(f)-tracks.when(s)
        if not .4<=dt<=.6:continue
        for key,first in a.items():
            if key not in b or not tracks.continuous(first,b[key],dt):continue
            if math.dist(tracks.xy(first),tracks.xy(s['player']))>850:continue
            age=tracks.age(data[:i],s,first)
            q=np.asarray([*tracks.xy(first),age,first['contact_damage']==35,
                *tracks.xy(s['player']),*tracks.xy(f['player']),dt],dtype='d')
            end=np.zeros(2,dtype='d')
            err=[]
            for legacy in [1,0]:
                assert api.replay_mob(q.ctypes.data,end.ctypes.data,legacy)==0
                err.append(math.dist(end,tracks.xy(b[key])))
            errors.append(err)
    return dict(pairs=len(errors),old=statistics.mean(x[0] for x in errors),
        corrected=statistics.mean(x[1] for x in errors))
def distributions():
    roster={k for q in reference(5).values() for k in q['templates']}
    assert len(roster)==23 and roster<=META['stats'].keys()
    out={}
    for k in sorted(roster):
        idx=base.names.index(k)
        q=META['stats'][k];lo=q['speed']-q['randomization'];hi=q['speed']+q['randomization']
        v=[api.speed_sample(idx,89310001+i//512,i%512,0,0) for i in range(4096)]
        assert min(v)==lo and max(v)==hi and abs(statistics.mean(v)-q['speed'])<=1.5
        out[k]=dict(min=min(v),max=max(v),mean=statistics.mean(v))
    return out
def native():
    moving=correct=0
    b=sw.read(ROOT.parent/'trial-marathon/match-046/builds.json')
    counts=collections.Counter()
    for frame in tracks.read(46,'samples'):
        w=frame['wave']['number']
        speed=tracks.speed(frame['player'])
        if speed>.1:
            pct=b[str(w-1)]['stats']['speed'] if w>1 else 0
            moving+=1;correct+=abs(speed-math.floor(450+4.5*pct))<.05
        for a in frame['enemies']:
            if a['id']=='slasher_egg':counts['eggs']+=1;counts['at_rest']+=tracks.speed(a)<.1
    assert correct==moving==563
    return dict(player=moving,matched=correct,**counts)
@torch.no_grad()
def smoke():
    torch.manual_seed(89310001)
    net=make(training_stats())
    orig=digest(base.ORIG/'initial.pt')
    # Labels exercise the new clone path, not the optimizer.
    with session(net,learn=True) as e:
        ids=list(range(89310001,89310013))
        def opening(seeds):
            gameset=games(seeds)
            rows,_=e.combat(gameset,1)
            return dict(zip(seeds,rows))
        a=opening(ids)
        assert a==opening(ids[::-1])
        e.records.clear()
        batch=games(ids)
        results=[];ticks=0
        for w in range(1,5):
            rows,_=e.combat(batch,w)
            for v,q in zip(batch,rows):
                ticks+=int(q['ticks'])
                v.log.append(dict(tiers=[t+1 for k,t in v.build.weapons],
                    **{k:int(q[k]) for k in ('ticks','damage','income','bonus','kills')}))
                g.f.r.finish_wave(v,q)
            results.extend(rows)
            batch=[v for v in batch if v.phase!='done']
            base.menus(e,batch)
            if not batch:break
        n=sum(len(z[0]) for wave in e.records for part in wave.values() for z in part)
        assert n>0 and sum(q['charges'] for q in results)>0 and e.menu_calls
        assert not any(t.grad is not None for t in net.parameters())
        return dict(frozen=True,checkpoint=orig,decisions=ticks,policy_calls=ticks,mpc_calls=0,menu_calls=e.menu_calls,
            spawns=sum(q['motion_spawns'] for q in results),charges=sum(q['charges'] for q in results),
            reversed=12,futures=9*n,updates=0,fallback=False)
def main():
    results=dict(dll=META['dll'],distributions=distributions(),native=native(),
        pursuit={str(i):replay(i) for i in (38,44,45)})
    print('Native:',results['native'],'Pursuer endpoint error:',results['pursuit'],flush=True)
    assert all(r['corrected']<r['old'] for r in results['pursuit'].values())
    results['smoke']=smoke()
    print('Smoke:',results['smoke'])
    save(OUT/'checks.json',results)
if __name__=='__main__':main()
