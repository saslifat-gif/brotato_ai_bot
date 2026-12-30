"""Frozen dodge head, continuous offline campaign. Generated offers/schedules."""
from train import load
from run import lib,P,ct,os,sys,csv,time,Path
from progression import *
import random,json
lib.start.argtypes=[ct.c_int]+[P]*6
lib.start_soldier.argtypes=lib.start.argtypes+[ct.c_int]
lib.start_soldier.restype=None
lib.soldier_counts.argtypes=[P]
lib.soldier_counts.restype=None
lib.result.argtypes=[P,P]
lib.result.restype=None
lib.counters.argtypes=[P]
lib.counters.restype=None
lib.use_stance.argtypes=[ct.c_int]
lib.use_stance.restype=None
assert lib.width()==WIDTH
# Abstract stat cards. No claim that their prices or frequency match live shops.
cards=dict(max_hp=3,armor=1,dodge=3,speed=3,hp_regeneration=2,lifesteal=1,
           percent_damage=5,attack_speed=5,ranged_damage=2,range=15,crit_chance=3,harvesting=5)
priority=dict(max_hp=8,armor=10,dodge=7,speed=6,hp_regeneration=7,lifesteal=6,
              percent_damage=5,attack_speed=8,ranged_damage=9,range=4,crit_chance=4,harvesting=3)
def shop(b,w,s,price_scale):
    rng=random.Random(s*100+w)
    def score(k):
        return priority[k]/(1+(b.stats[k]-(10 if k=='max_hp' else 0))/(cards[k]*4))
    def give(k):
        b.stats[k]+=cards[k]
    def intermission(levels,crates):
        history=[]
        for _ in range(crates):
            k=rng.choice(list(cards));give(k);history.append('crate_'+k)
        for _ in range(levels):
            k=max(rng.sample(list(cards),4),key=score);give(k);history.append('free_'+k)
        # Four slots, at most one Slingshot per page. Ignore non-stat equipment.
        for roll in range(9):
            weapon=rng.random() < (.65 if w<=3 else .35)
            tier=1+int(rng.random()<min(.55,.03*w))+int(rng.random()<max(0,(w-10)*.02))
            page=rng.sample(list(cards),4-int(weapon))
            if weapon:
                cost=round((15+3*w)*1.8**(tier-1)*price_scale)
                if b.cash>=cost and b.promote(tier):b.cash-=cost;history.append('sling'+str(tier))
            for k in sorted(page,key=score,reverse=True):
                cost=round((18+4*w)*price_scale)
                if b.cash>=cost and score(k)>=2 and (len(b.weapons)>=6 or roll>=2):
                    b.cash-=cost
                    give(k);history.append(k)
            fee=reroll_fee(w,roll)
            if roll==8 or b.cash<fee+round((15+3*w)*price_scale):break
            b.cash-=fee;history.append("reroll")
        assert b.cash>=0
        return " ".join(history+["leave"])
    return intermission

# The archived Streamer154 scenario used the last two entries in KINDS.
# Keep its draw order while moving both wave 20 bosses out of the elite pool.
legacy_encounter=False
def schedule(s):
    rng=random.Random(s)
    waves=[rng.choice(pair) for pair in [(11,12),(14,15),(17,18)]]
    elite={};horde=[]
    for w,hp,kind in zip(waves,[6000,9000,12000],rng.sample(KINDS[:8] if legacy_encounter else (KINDS[:3]+KINDS[8:]+KINDS[5:8]),3)):
        if w<17 and rng.random()<.33:horde.append(w)
        else:elite[w]={kind:(hp,rng.randint(650,950))}
    names=KINDS[8:] if legacy_encounter else ('predator','invoker')
    elite[20]={k:(12000 if legacy_encounter else 30712,rng.randint(650,950)) for k in names}
    return elite,horde

training_sink=None

def batch(ids,w,builds,routes,net,save,pad=0):
    n=len(ids)
    seeds=np.array([s+w*100000 for s in ids],'i')
    rows=np.zeros((n,WIDTH),'f');enc=np.zeros_like(rows)
    opts=np.zeros((n,3),'f');attrs=np.zeros((n,16),'f');rates=np.zeros((n,9),'f')
    for i,s in enumerate(ids):
        b=builds[s]
        rows[i],opts[i]=opening(b,w,roll_crit=True)
        attrs[i]=b.attributes()
        bosses,hordes=routes[s]
        rows[i,HORDE]=w in hordes
        a=ARRIVALS[w,w in hordes]
        rates[i,:len(a)]=a
        enc[i]=encounter(rows[i],bosses.get(w,{}),random.Random(int(seeds[i])))
    args=[n]+[a.ctypes.data for a in (seeds,rows,enc,opts,attrs,rates)]
    first=builds[ids[0]]
    if isinstance(first,Soldier):
        lib.start_soldier(*args,first.stop_to_fire)
    else:
        lib.start(*args)
    x=np.zeros((max(pad,n),216),'f');m=np.zeros((n,10),'f')
    recording=save in ids
    if recording:
        sys.stdout.flush();old=os.dup(1);f=open(f'frames/{w}.json','wb');os.dup2(f.fileno(),1)
    try:
        for t in range(duration(w)*24):
            y = np.full((n,9), -1, 'f') if training_sink and t%8==0 else None
            lib.observe_all(x.ctypes.data if net else None, None if y is None else y.ctypes.data, 6)
            if y is not None:
                active = y[:,0]>=0
                training_sink(x[:n][active], y[active])
            cost=net(x) if net else None
            lib.move_all(cost.ctypes.data if net else None,m.ctypes.data,None,ids.index(save)+1 if recording else 0)
            if not ((m[:,7]>0)&(m[:,0]==t+1)).any():break
    finally:
        if recording:
            lib.flush_trace();os.dup2(old,1);os.close(old);f.close()
    r=np.zeros((n,28),'f');d=np.zeros((n,8),'f')
    lib.result(r.ctypes.data,d.ctypes.data)
    assert np.isfinite(r).all() and np.isfinite(d).all() and np.array_equal(r[:,1],m[:,7])
    return r,d,m

def campaign(name,first,n,scale,save=None,counts=None,loadout=Loadout):
    ids=list(range(first,first+n));routes={s:schedule(s) for s in ids}
    builds={s:loadout() for s in ids}
    net=load(name)
    start=time.time()
    if save:Path('frames').mkdir(exist_ok=True)
    out=[]
    for w in range(1,21):
        if not ids:break
        survivors=[]
        r,d,m=batch(ids,w,builds,routes,net,save,(counts or {}).get(w,0))
        counter=np.zeros((len(ids),2),'i')
        lib.counters(counter.ctypes.data)
        if isinstance(builds[ids[0]],Soldier):
            attacks=np.zeros_like(counter)
            lib.soldier_counts(attacks.ctypes.data)
        for i,s in enumerate(ids):
            b=builds[s]
            bosses,hordes=routes[s]
            event='+'.join(bosses.get(w,{})) or ('horde' if w in hordes else 'regular')
            row=dict(policy=name,scale=scale,seed=s,wave=w,event=event,ticks=int(d[i,7]),clear=int(r[i,1]),both_killed=int(d[i,4]),
                     bosses_left=int(d[i,3]),hp_start=int(r[i,10]),hp_end=int(r[i,2]),hp_max=int(d[i,6]),damage=int(r[i,3]),
                     kills=int(r[i,6]),hits=int(m[i,9]),warning=int(m[i,4]),bullet=int(m[i,5]),body=int(m[i,6]),
                     armor=b.stats['armor'],speed=b.stats['speed'],dodge=b.stats['dodge'],ranged=b.stats['ranged_damage'],
                     guns='-'.join(map(str,sorted(b.weapons,reverse=True))),level=b.level,xp=float(b.xp),cash=b.cash,
                     bag=b.bank,earned=int(r[i,7]),harvest=b.stats['harvesting'],spent=0,actions='',income=int(r[i,9]),stopped=int(counter[i,0]),payments=int(counter[i,1]),turrets=b.stats['damage_turrets'])
            if isinstance(b,Soldier):
                row.update(volleys=int(attacks[i,0]),pellets=int(attacks[i,1]))
            if row['clear']:
                assert row['ticks']==duration(w)*24 or (w==20 and row['both_killed'])
                assert bool(d[i,5])==(w in bosses)
                survivors.append(s)
                if w<20:
                    gains=b.earn(r[i],d[i])
                    before=b.cash
                    b.last_visit=shop(b,w,s,scale)(gains,int(d[i,2]))
                    row["actions"]=b.last_visit or ""
                    row['spent']=before-b.cash
            out.append(row)
        print(name,scale,'wave',w,'entered',len(ids),'cleared',len(survivors),'mean HP',round(float(r[:,10].mean()),1),'time',round(time.time()-start,1),flush=True)
        ids=survivors
    return out
def write(path,rows):
    with open(path,'w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
    name,scale,n=sys.argv[1:4]
    write(f'{name}-{scale}.csv',campaign(name,6000,int(n),float(scale)))
