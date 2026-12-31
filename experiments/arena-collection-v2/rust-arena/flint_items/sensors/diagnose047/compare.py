"""Offline, independent wave transplants. No optimizer, menus, bridge or game control."""
from pathlib import Path
import sys,json,gzip,math,random
from collections import Counter,defaultdict
from statistics import mean
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'strike'))
import motion_model as mm
from motion_model import *
from common_arena.encounters import reference
M=ROOT.parent/'trial-marathon/match-047'
C=ROOT/'runs/flint-strike1-resume-90610001/batch-03'
LIB=ROOT/'target/diagnose047/read.dll'
O=ROOT/'runs/diagnose047-90710001'
m=base.m
N=24
seed=90710001
assert digest(C/'joint.pt')==sw.read(M/'joint_strike.json')['checkpoint']
assert sw.read(M/'verified.json')['victory']
build=sw.read(M/'builds.json')
waves={q['wave']:q for q in map(json.loads,(M/'waves.jsonl').read_bytes().splitlines())}
frames=defaultdict(list)
for q in map(json.loads,gzip.open(M/'samples.jsonl.gz')):
    frames[q['wave']['number']].append(q)
def ts(f):return f['wave']['duration']-f['wave']['time_left']
def plans(w):
    # Population increments include enemies that died between frames. Use
    # new visible tracks for approximate species proportions, not occupancy.
    prev=set();peak=0;maj={};mix=defaultdict(Counter);templates={};timebins=[]
    unsupported=set();allmix=Counter()
    for f in frames[w]:
        t=ts(f);active=set()
        for a in f['enemies']:
            k=a['id'];key=k,a['runtime_id'];active.add(key)
            if k not in base.names:unsupported.add(k);continue
            templates[k]=dict(a,speed=200)
            if a['is_boss'] or a['is_elite']:maj.setdefault(k,max(0,t-.25))
            elif key not in prev:mix[int(t//5)][k]+=1;allmix[k]+=1
        prev=active
        n=f['counters']['kills']+f['counters']['roster_count']
        timebins.append((t,max(0,n-peak)));peak=max(peak,n)
    return dict(maj=maj,mix=mix,templates=templates,events=timebins,peak=peak,unsupported=sorted(unsupported),allmix=allmix)
obs={w:plans(w) for w in waves}
def recorded(w,s):
    z=obs[w];assert not z['unsupported']
    rng=random.Random(f'{s}/recorded/{w}')
    events=list((t,k) for k,t in z['maj'].items())
    debt=len(events);prev=0
    for t,count in z['events']:
        skip=min(debt,count);debt-=skip
        mix=z['mix'].get(int(t//5)) or z['allmix']
        for k in rng.choices(list(mix),list(mix.values()),k=count-skip):
            events.append((rng.uniform(prev,t),k))
        prev=t
    assert len(events)==z['peak']
    if w==20:
        # Only the observed 38 seconds are compared; use mean observed
        # arrivals after censoring for the full-timer sensitivity run.
        mix=z['allmix']
        for k in rng.choices(list(mix),list(mix.values()),k=round((90-prev)*(len(events)-2)/prev)):
            events.append((rng.uniform(prev,90),k))
    return [(t,z['templates'][k],rng.random(),rng.random()) for t,k in sorted(events)]
def prepare(game,w,arm):
    f=frames[w][0];c=f['combat'];b=game.build
    prev=build.get(str(w-1),{})
    for k in prev.get('items',[]):
        if k in m.ALL:b.apply(m.ALL[k])
    b.weapons=[(m.gear.FLINT,int(k[-1])-1) for k in prev.get('weapons',['weapon_ghost_flint_1'])]
    b.level=prev.get('level',1);b.bank=prev.get('bag_after_wave',0);b.cash=waves[w]['start_cash']
    b.hp_cap=prev.get('stats',{}).get('hp_cap',99999999)
    # Native stats already contain the weapon set and scaling effects.
    b.scaling.clear();b.next_stats.clear()
    b.stats.update({k:v-b.stats[k] for k,v in prev.get('stats',{}).items()})
    b.stats['armor']=c['armor']+len(b.weapons)-1
    b.stats['dodge']=round(100*c['dodge'])-6*(len(b.weapons)-1)
    b.stats['attack_speed']=c['attack_speed']
    b.stats['max_hp']=f['player']['max_health']
    game.battle=a=m.Fight(b,w,game.seed)
    a.start_hp=a.player['health']=waves[w]['start_hp']
    a.player['max_health']=f['player']['max_health']
    b.cash=waves[w]['start_cash']
    expected=c['weapons'];combat=a.state['combat']
    assert len(expected)==len(b.weapons)==len(combat['weapons'])
    deltas=[]
    for u,v in zip(combat['weapons'],expected):
        deltas.append([u['damage'],v['damage'],u['range'],v['range'],u['cooldown_frames']+1,v['cooldown_duration']])
        for k in ['damage','crit_chance','crit_damage','range','cooldown_seconds']:
            if arm!='formula' or k=='cooldown_seconds':u[k]=v[k]
    combat['weapon_range']=c['weapon_range']
    # Keep full modeled period: the bridge cooldown field excludes part of the swing.
    if arm in ('recorded','formula'):
        a.spawns=recorded(w,game.seed)
        a.state['wave']['is_horde']=f['wave']['is_horde']
    assert a.stats['armor']==c['armor'] and abs(min(.6,a.stats['dodge']/100)-c['dodge'])<.001
    return dict(tiers=[k+1 for _,k in b.weapons],hp=a.start_hp,maxhp=a.player['max_health'],armor=a.stats['armor'],dodge=a.stats['dodge'],speed=combat['move_speed'],extra=a.stats['number_of_enemies'],enemy_hp=a.stats['enemy_health'],enemy_speed=a.stats['enemy_speed'],periods=deltas)
def instrument():
    lib=ct.CDLL(str(LIB))
    for name in ('describe_live','revise_live','observe_plus','steer_plus','plan_plus','labels','set_shapes','set_motion','motion_counts'):
        src=getattr(mm.api,name);fn=getattr(lib,name);fn.argtypes=src.argtypes;fn.restype=src.restype
    assert not lib.attack_tests() and not lib.motion_tests() and not lib.volume_tests(*map(base.names.index,['charger','bruiser','baby_alien']))
    lib.snapshot.argtypes=[P,I,P];lib.snapshot.restype=None
    mm.api=lib
    orig=mm.Controller.planner
    def monitor(self,games,w):
        self.acc=np.zeros((len(games),10),np.float64)
        clock=Counter()
        decide=orig(self,games,w)
        def step(lane,a,k,*args):
            if clock[a]%12==3:lib.snapshot(lane.ptr,k,self.acc.ctypes.data+80*a)
            clock[a]+=1
            decide(lane,a,k,*args)
        return step
    mm.Controller.planner=monitor
@torch.no_grad()
def main():
    mode=sys.argv[1]
    if mode!='stock':instrument()
    if mode=='full':
        O.mkdir(exist_ok=False)
        save(O/'manifest.json',dict(checkpoint=digest(C/'joint.pt'),base=digest(DLL),probe=digest(LIB),source=digest(Path(__file__)),samples=digest(M/'samples.jsonl.gz'),seed=seed,n=N,mpc=False,fallback=False,updates=0))
    torch.manual_seed(seed)
    net=make(training_stats(),C)
    with session(net) as e:
        for w in (range(1,21) if mode=='full' else [4,7,17,20]):
            n=N if mode=='full' else 3
            arms=['standard']+([] if obs[w]['unsupported'] else ['recorded','formula'])
            batch=games([seed+100*w+i for arm in arms for i in range(n)])
            for i,x in enumerate(batch):details=prepare(x,w,arms[i//n])
            rows,_=e.combat(batch,w,limit=0 if mode=='full' else 144)
            for i,(x,r) in enumerate(zip(batch,rows)):
                assert x.routes[-1]['policy_calls']==r['ticks'] and x.routes[-1]['mpc_calls']==0
                r.update(seed=x.seed,arm=arms[i//n])
                if mode=='full':
                    acc=e.acc[i];r['observed']=(acc[1:]/max(1,acc[0])).tolist()
            if mode!='full':
                print(w, [r['kills'] for r in rows],details)
                q=LIB.parent/('parity-%d.json'%w)
                if mode=='stock':save(q,rows)
                else:assert sw.read(q)==rows
                continue
            print('wave',w,'native',waves[w]['damage'],waves[w]['kills'],'sim clear/damage/kills',[(sum(r['status']!=1 for r in rows[j:j+n]),round(mean(r['damage'] for r in rows[j:j+n]),1),round(mean(r['kills'] for r in rows[j:j+n]))) for j in range(0,len(rows),n)],flush=True)
            save(O/f'w{w:02}.json',dict(wave=w,setup=details,unsupported=obs[w]['unsupported'],peak=obs[w]['peak'],weights=obs[w]['allmix'],rows=rows))
        assert not e.records and not e.shop_samples
        print('done',mode,'max graph delta',e.max_delta)
if __name__=='__main__':main()
