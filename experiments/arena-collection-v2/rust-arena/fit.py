"""Reduce completed D5 recordings to anonymous combat distributions. No policy actions."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median, mean
import gzip, json, math, hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TRAIN=(21,29,30,31,32,34,35,36,37,38,40,43,44)
HOLDOUT=45
def folder(n):
    return ROOT/'trial-marathon'/f'match-{n:03d}'
def read(p):
    return json.loads(p.read_bytes())
def checked(n):
    path=folder(n)
    v=read(path/'verified.json')
    if (v['danger']!=5 or v['retries'] or v.get('partial_trial') or
        v['wave']!=v['native_waves'] or v['phase'] not in ('victory','game_over') or
        v['enemy_scaling']!={'health':1,'speed':1,'damage':1}):
        raise ValueError(f'Not a completed standard D5 recording: {n}')
    return path
def frames(n,stream='samples'):
    with gzip.open(checked(n)/(stream+'.jsonl.gz')) as f:
        for line in f:yield json.loads(line)
def xy(o,key='position'):
    return tuple(o[key][k] for k in 'xy')
def speed(o):
    return math.hypot(*xy(o,'velocity'))
def time(s):
    return s['wave']['duration']-s['wave']['time_left']
def modifiers(path):
    out={}
    with (path/'shop.jsonl').open('rb') as f:
        for line in f:
            if b'next_wave' not in line:continue
            row=json.loads(line)
            if row.get('selected_role')!='next_wave':continue
            effects=Counter()
            for it in row['build']['items']:
                for e in it.get('effects',[]):
                    if e['key'] in ('number_of_enemies','enemy_health','xp_gain','torture','blood_donation'):
                        effects[e['key']]+=e['value']
            out[row['wave']['number']+1]=effects
    return out
def percentile(a,f):
    return sorted(a)[int((len(a)-1)*f)]

def population(s):
    # Detailed enemy snapshots cover only the nearest 64. roster_count is
    # the bridge's uncapped set of present enemy IDs, independent of visibility.
    c=s['counters']
    visible=len(s['enemies'])
    return c['kills']+max(visible,c.get('roster_count') or 0)

def fit():
    if HOLDOUT in TRAIN or set(TRAIN)&{5,6,8,13,20,25,26}:raise ValueError('test leakage')
    tables=defaultdict(list);stats=defaultdict(list)
    guns=defaultdict(list);bullets=[];hostile=defaultdict(list)
    maps={};sources={};schedules={}
    audit=Counter()
    for n in TRAIN:
        path=checked(n);v=read(path/'verified.json')
        mods=modifiers(path);builds=read(path/'builds.json')
        sources[n]=hashlib.sha256((path/'samples.jsonl.gz').read_bytes()).hexdigest()
        by_wave=defaultdict(list)
        for s in frames(n):by_wave[s['wave']['number']].append(s)
        pattern=[]
        for w,group in sorted(by_wave.items()):
            first=group[0];duration=int(first['wave']['duration'])
            maps[w]=[first['arena']['width'],first['arena']['height'],duration]
            extra=mods.get(w,Counter(number_of_enemies=50 if v['character']=='Loud' else 0))
            mult=1+extra['number_of_enemies']/100
            hpmod=1+extra['enemy_health']/100
            major={};regular=Counter();counts=Counter();prior={}
            peak=0;active=0
            for s in group:
                t=time(s);sec=min(duration-1,max(0,int(t)))
                now={};near=False
                for e in s['enemies']:
                    name=e['id'];key=(name,e['runtime_id']);now[key]=e
                    pos=xy(e);distance=math.dist(pos,xy(s['player']))
                    near|=distance<=s['combat'].get('weapon_range',0)
                    boss=int(e.get('is_boss',False));elite=int(e.get('is_elite',False))
                    if boss or elite:
                        major.setdefault(name,max(0,t-.25))
                    elif key not in prior or math.dist(xy(prior[key]),pos)>1000:
                        regular[sec,name]+=1
                    stats[w,name].append((e['max_health']/hpmod,e['contact_damage'],e['radius'],speed(e),boss,elite))
                active+=near
                prior=now
                pop=population(s)
                hidden=pop-s['counters']['kills']-len(now)
                audit['frames']+=1
                audit['truncated']+=int(hidden>0)
                audit['max_hidden']=max(audit['max_hidden'],hidden)
                counts[sec]+=max(0,pop-peak)
                peak=max(peak,pop)
                for shot in s['projectiles']:
                    vel=speed(shot)
                    if shot.get('hostile') and 50<vel<2000:hostile[w].append(vel)
                    elif v['weapon']=='SMG' and not shot.get('hostile') and 500<vel<6000:bullets.append(vel)
            tag='boss' if w==20 else 'elite' if major else 'horde' if first['wave']['is_horde'] else 'normal'
            pattern.append(tag)
            for t in major.values():
                j=min(counts,key=lambda i:abs(i-t) if counts[i]>0 else 1e9)
                counts[j]=max(0,counts[j]-1)
            for j in range(0,duration,2):
                # Censored recordings contribute complete intervals only.
                if time(group[-1])<j+1.55 and not (time(group[-1])>duration-1.2 and j>=duration-2):continue
                comp=Counter()
                for (sec,k),num in regular.items():
                    if j<=sec<j+2:comp[k]+=num/mult
                tables[w,tag,j].append((sum(counts[i] for i in (j,j+1))/mult,comp))
            if major:tables[w,tag,'major'].append(major)
            if v['weapon']=='SMG' and str(w-1) in builds and str(w) in builds and active>=20 and time(group[-1])>duration-1.5:
                # Exclude merges and newly purchased weapons (zero native damage).
                prev=builds[str(w-1)];after=builds[str(w)]
                m=dict(zip(prev['weapons'],first['combat']['weapons']))
                for k,d in zip(after['weapons'],after['weapon_damage']):
                    if not d or not int(d) or k not in m or not k.startswith('weapon_smg'):continue
                    g=m[k];eff=g['damage']*(1+max(0,g['crit_chance'])*(g['crit_damage']-1))
                    rate=int(d)/eff/(duration*active/len(group))
                    if 1<rate<24 and g['id']=='weapon_smg' and 1<=g['cooldown_frames']<=10:guns[g['cooldown_frames']].append(rate)
        if v['victory'] and len(pattern)==20:schedules[n]=pattern
        print('calibrated',n,len(by_wave),flush=True)
    waves={}
    for w in range(1,21):
        species={}
        for (wave,name),vals in stats.items():
            if wave!=w:continue
            # Keep the lower contact state separate from Buffer upgrades.
            base=percentile([r[1] for r in vals],.1)
            rows=[r for r in vals if r[1]==base]
            hp,damage,radius,v,boss,elite=zip(*rows)
            walk=median([x for x in v if 45<x<800] or [0])
            species[name]=[max(1,round(median(hp))),max(1,base),median(radius),round(walk,2),int(any(boss)),int(any(elite))]
        tags=sorted({k[1] for k in tables if k[0]==w})
        variants={}
        for tag in tags:
            bins=[];keys=[j for ww,tt,j in tables if ww==w and tt==tag and isinstance(j,int)]
            if not keys:continue
            for j in range(0,maps[w][2],2):
                # Right censoring (e.g. early boss kill): borrow closest observed bin.
                data=tables[w,tag,min(keys,key=lambda k:abs(k-j))]
                counts=[q[0] for q in data]
                mix=sum((q[1] for q in data),Counter())
                bins.append([round(median(counts),3),{k:round(v,3) for k,v in sorted(mix.items())},len(data),j in keys])
            variants[tag]=dict(major=tables.get((w,tag,'major'),[]),bins=bins)
        if not variants:raise ValueError(w)
        waves[w]=dict(map=maps[w],species=species,variants=variants,shot_speed=round(median(hostile[w] or [450])))
    # Upper quartile of realized hits/second in range. Proxy, not exact trigger times.
    rates={k:[round(percentile(v,.75),3),len(v)] for k,v in guns.items() if len(v)>=4}
    return dict(schema=2,roster_audit=dict(audit),fit_sources=sources,patterns=schedules,bullet_speed=round(median(bullets)),rates=rates,waves=waves)
if __name__=='__main__':
    profile=fit();dest=HERE/'profile.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(profile,separators=(',',':'),allow_nan=False));tmp.replace(dest)
    print('SMG',profile['rates'],profile['bullet_speed'],'waves',len(profile['waves']))
