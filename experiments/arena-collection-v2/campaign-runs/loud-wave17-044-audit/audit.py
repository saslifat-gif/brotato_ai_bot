"""Offline match-044 diagnosis. Run with bota_ai python -B. No game, save, training or deployment."""
from pathlib import Path
from collections import Counter
from statistics import median, mean
import sys, json, math, gzip, subprocess, tempfile, ctypes as ct, _ctypes

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BASE = ROOT/'offline-loud-smg-campaign11'
MATCH = ROOT/'trial-marathon/match-044'
START, N = 68147001, 32
sys.path.insert(0,str(BASE))
from route import Route
from tune import Loud, r, torch, FAST
from native import np, WIDTH, AGES, spawn_row
from batch import cost
from v4 import loud_move
from common_arena.battle import Battle
from common_arena.encounters import reference, REFERENCES

def read(name):
    return json.loads((MATCH/name).read_bytes())

def stream(name):
    with gzip.open(MATCH/(name+'.jsonl.gz')) as f:
        for line in f:
            yield json.loads(line)

def xy(o, key='position'):
    return tuple(o[key][k] for k in 'xy')

def speed(o):
    return math.hypot(*xy(o,'velocity'))

def sec(f):
    return f['wave']['duration']-f['wave']['time_left']

def build_probe(tmp):
    cmd = [ROOT/'.builder-compiler/ziglang/zig.exe','cc','-target','x86_64-windows-gnu']
    subprocess.run([*cmd,'-std=c++17','-O3','-fno-exceptions','-fno-rtti','-ffp-contract=off',
        '-fno-fast-math','-mfma','-c',OUT/'probe.cpp','-o','probe.o'],cwd=tmp,check=True)
    subprocess.run([*cmd,'-shared','probe.o','-o','probe.dll'],cwd=tmp,check=True)
    lib = ct.CDLL(str(Path(tmp)/'probe.dll'))
    P,I = ct.c_void_p,ct.c_int
    for name, ret, args in [('chase',I,[P,I,P,P]),('create',P,[I,P,P]),('destroy',None,[P]),
            ('inject',None,[P,P,I,P,P]),('decide_one',I,[P,ct.c_double,P,P,P,P,P])]:
        f = getattr(lib,name)
        f.argtypes,f.restype = args,ret
    return lib

def geometry(lib, hits, template):
    results = []
    for hit in hits:
        frames = hit['frames']
        last = frames[-1]
        player = last['player']
        assert player['radius']==21
        def gap(o):
            return math.dist(xy(o),xy(player))-o['radius']-player['radius']
        near = sorted(last['enemies'],key=gap)
        enemy = near[0]
        assert enemy['id']=='pursuer' and enemy['radius']==template['radius']
        track = [next(e for e in f['enemies'] if e['runtime_id']==enemy['runtime_id']
                      and e['id']=='pursuer') for f in frames]
        assert all((o['max_health'],o['contact_damage'])==(1379,35) for o in track)
        assert all(math.dist(xy(a),xy(b))<850*(sec(f2)-sec(f1))
                   for a,b,f1,f2 in zip(track,track[1:],frames,frames[1:]))
        path = np.array([[sec(f),*xy(f['player']),*xy(f['player'],'velocity')] for f in frames],dtype='d')
        row = dict(tick=last['tick'],time=sec(last),duration=sec(last)-sec(frames[0]),lost=hit['lost'],
                   nearest=enemy['id'],runtime_id=enemy['runtime_id'],hp=enemy['health'],
                   max_hp=enemy['max_health'],contact=enemy['contact_damage'],speed=speed(enemy),
                   player_speed=speed(player),gap=gap(enemy),next_enemy_gap=gap(near[1]),
                   nearest_bullet_gap=min((gap(o) for o in last['projectiles'] if o.get('hostile',True)),default=None),
                   warnings=len(last['attack_indicators']))
        for name,v in [('arena',template['speed']),('fast',675.)]:
            spec = np.array([*xy(track[0]),enemy['radius'],v],dtype='d')
            out = np.empty(3,dtype='d')
            overlap = lib.chase(path.ctypes.data,len(path),spec.ctypes.data,out.ctypes.data)
            assert overlap in [0,1]
            row[name] = dict(speed=v,overlap=overlap,endpoint_error=math.dist(out[:2],xy(enemy)),
                             min_sampled_gap=float(out[2]))
        results.append(row)
    return results

class Observe:
    """Tap the packed bridge frame and the sampled proposal; do not change either."""
    def __init__(self, lib):
        self.lib=lib
        self.pressure=lib.pressure
    def observe_live(self,frame,n,c,*args):
        self.frame,self.c=frame[:n].copy(),c.copy()
        self.lib.observe_live(frame,n,c,*args)
    def choose_live(self,a,*args):
        self.proposed=a
        return self.lib.choose_live(a,*args)

def parity(lib,engine,hits):
    # Paired synthetic random draws. These are not the unlogged native draws.
    # Restart histories at gaps; the external live safety arbiter is not tested.
    movement=loud_move.Movement()
    movement.lib=obs=Observe(movement.lib)
    cb=engine.lanes[0].live
    P=ct.c_void_p
    fn=(P*3)(*[ct.cast(getattr(cb,k),P) for k in ('observe_live','pressure','choose_live')])
    pool=lib.create(1,movement.dirs.ctypes.data,fn)
    assert pool
    game=Loud(START)
    game.cfg='burst:radius'
    style=np.array(engine.style(game,17),dtype='d')
    assert np.array_equal(style,movement.styles[17])
    frames={f['tick']:f for h in hits for f in h['frames']}
    past=[];prev=0;prior=-100;count=Counter(n=0,proposal_match=0,planned_match=0)
    torch.manual_seed(401703)
    try:
        for tick,f in sorted(frames.items()):
            if tick-prior>3:
                movement.wave=None
                movement.tracker=loud_move.ShotTracker()
                past=[];prev=0
            # Same nine-way exponential race used by Batch and torch.multinomial.
            gen=torch.Generator().set_state(torch.get_rng_state())
            draw=torch.empty(9).exponential_(generator=gen).numpy()
            live_action=movement.predict(f,prev)[0]
            row=np.zeros((1,WIDTH),'f')
            assert 1<=len(obs.frame)<=321 and obs.c.size==5
            lib.inject(pool,obs.frame.ctypes.data,len(obs.frame),obs.c.ctypes.data,row.ctypes.data)
            hist=row[0,216:1296].reshape(5,216)
            for j,age in enumerate(AGES):
                hist[j]=past[-min(age,len(past))] if past else row[0,:216]
            past.append(row[0,:216].copy())
            raw=cost(engine.model,torch.from_numpy(row).cuda()).cpu().contiguous().numpy()
            rec=np.zeros(4,'f')
            sim_action=lib.decide_one(pool,f['combat']['weapon_range'],style.ctypes.data,raw.ctypes.data,
                row[0,1360:].ctypes.data,draw.ctypes.data,rec.ctypes.data)
            assert sim_action in range(9)
            count.update(n=1,proposal_match=int(obs.proposed==int(rec[0])),planned_match=int(live_action==sim_action))
            prev,prior=f['applied'],tick
    finally:
        lib.destroy(pool)
    return dict(count, scope='unique pre-hit frames, common packed observations and draws; pre-safety only')

def transplant(seed, saved, items, native):
    g=Loud(seed)
    g.cfg='burst:radius'
    b=g.build
    b.weapons=[('weapon_smg',int(x[-1])-1) for x in saved['weapons']]
    b.cash,b.level,b.bank=saved['gold'],saved['level'],saved['bag_after_wave']
    b.items=Counter(saved['items'])
    b.stats=Counter(saved['stats'])
    # Saved range is effective: remove the weapon-set bonus before effective() reapplies it.
    b.stats['range']-=b.effective()['range']-saved['stats']['range']
    for name in ('number_of_enemies','xp_gain'):
        b.stats[name]=sum(e['value'] for item in items for e in item['effects'] if e['key']==name)
    assert b.stats['number_of_enemies']==35
    g.battle=Battle(b,17,seed)
    scene=g.battle.state
    assert scene['player']['health']==native['player']['health']==73
    assert scene['combat']['armor']==native['combat']['armor']==9
    assert scene['combat']['move_speed']==round(speed(native['player']))==639
    assert len(b.weapons)==len(native['combat']['weapons'])==6
    for a,z in zip(scene['combat']['weapons'],native['combat']['weapons']):
        assert all(a[k]==z[k] for k in ['id','damage','range','cooldown_frames','projectiles'])
        assert a['crit_chance']==max(0,z['crit_chance'])
    return g

def waves(engine,samples):
    saved=read('builds.json')['16']
    items=json.loads((MATCH/'shop.jsonl').read_bytes().splitlines()[-1])['build']['items']
    assert [i['id'] for i in items]==saved['items']
    native=next(s for s in samples if round(speed(s['player']))==639)
    seeds=range(START,START+N)
    assert set(seeds).isdisjoint(r.read(r.D/'trained/trained.json')['train_seeds'])
    for path in BASE.glob('trials/*/results.json'):
        q=r.read(path)
        assert set(seeds).isdisjoint(range(q['start'],q['start']+q['count']))
    games=[transplant(seed,saved,items,native) for seed in seeds]
    # Same unmodified campaign DLL used in the 64-pair benchmark. Capture one
    # time-matched snapshot per lane, then let each wave finish.
    snapshot={}
    original=engine.guide
    def tap(games,w,obs,adj):
        steer=original(games,w,obs,adj)
        def step(lane,a,k):
            if a not in snapshot and lane.result(0)['ticks']>=578:
                snapshot[a]=[lane.result(i) for i in range(k)]
            steer(lane,a,k)
        return step
    engine.guide=tap
    full,_=engine.combat(games,17)
    early=[s for a in sorted(snapshot) for s in snapshot[a]]
    assert len(early)==N and all(x['ticks']==578 or x['status']==1 for x in early)
    fields=['ticks','damage','hp','kills','enemies','status']
    def values(row):
        return {k:int(row[k]) for k in fields}
    return dict(n=N,wave=17,starting_stats=games[0].battle.opening,
        note='Stock arena; native combat stats and guns, generated spawns, unknown XP progress set to 0. Torture healing restriction and native safety arbiter not simulated.',
        timed_at=578/24,median_damage_at_24s=median(x['damage'] for x in early),
        median_kills_at_24s=median(x['kills'] for x in early),median_enemies_at_24s=median(x['enemies'] for x in early),
        clears=sum(x['status']==2 for x in full),mean_full_damage=mean(x['damage'] for x in full),
        median_full_damage=median(x['damage'] for x in full),decisions=sum(int(x['ticks']) for x in full),
        rows=[dict(seed=s,at_24s=values(a),end=values(b)) for s,a,b in zip(seeds,early,full)])

@torch.no_grad()
def main():
    if (OUT/'results.json').exists(): raise FileExistsError(OUT/'results.json')
    settings=read('settings.json')
    pins=settings['weights']
    assert loud_move.pins()==pins
    assert r.digest(BASE/'combat.dll')==r.digest(FAST/'combat.dll')
    for k in ['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']:
        assert r.digest(r.D/'trained'/k)==pins[k]
    hits=[h for h in stream('hits') if h['frames'][-1]['wave']['number']==17]
    samples=[s for s in stream('samples') if s['wave']['number']==17]
    live=read('verified.json')['final_wave']
    assert len(hits)==live['hits']==4 and sum(h['lost'] for h in hits)==live['damage']
    plan=reference(5)[17]
    spec=plan['templates']['pursuer']
    assert spawn_row((0,spec,0,0))[12:15]==(True,spec['speed'],0)
    result=dict(match=44,native=live,arena_reference=REFERENCES[5],arena_pursuer=spec,
                scheduled_majors=plan['majors'],weights={k:pins[k] for k in ['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']},
                notes='No direct attacker ID. Closest body at last pre-hit frame. Fixed-path overlap is geometry only; not a damage or wave replay.')
    with tempfile.TemporaryDirectory() as tmp:
        lib=build_probe(tmp)
        try:
            result['windows']=rows=geometry(lib,hits,spec)
            for key in ['arena','fast']:
                print(key,'overlaps',sum(r[key]['overlap'] for r in rows),'mean endpoint error',mean(r[key]['endpoint_error'] for r in rows),flush=True)
            engine=Route(N,2,True)
            try:
                result['movement_check']=parity(lib,engine,hits)
                print(result['movement_check'],flush=True)
                result['simulated_wave']=waves(engine,samples)
                print({k:v for k,v in result['simulated_wave'].items() if k!='rows'},flush=True)
            finally:
                engine.close()
        finally:
            _ctypes.FreeLibrary(lib._handle)
    with (OUT/'results.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)

if __name__=='__main__':
    main()
