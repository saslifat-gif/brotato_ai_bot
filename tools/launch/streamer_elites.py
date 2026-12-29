"""Causal elite track reconstruction for the numerical arena."""
from collections import defaultdict
from math import hypot
import numpy as np

KINDS=('croc','mantis','rhino','predator','invoker','butcher','colossus','mom','monk','gargoyle')
BASE_SPEED=(350,250,250,300,200,200,300,250,350,350)
WIDTH=12
RADII={'colossus':48,'mom':56}


def tracks(decisions,*,limit=len(KINDS)):
    """Recover elapsed phases from the high-rate observations up to each tick."""
    states={}
    for d in decisions:
        context=d.get('boss_context')
        if not context:
            continue
        t=d['timestamp_ms']
        w=d['wave_number']
        for threat in context['threats']:
            name=threat['id']
            if name not in KINDS[:limit]:
                continue
            kind=KINDS.index(name)+1
            key=(w,name)
            x,y=threat['position']
            px,py=context['player']
            vx,vy=threat['velocity']
            speed=hypot(vx,vy)
            phase=2 if speed>600 else 1 if speed<50 else 0
            last=states.get(key)
            if not last or t-last['time']>150:
                last=dict(phase=-1,slow=0.,dash=False,warning=-1,slashes=0)
            if phase==1 and last['phase'] in (2,3,-1):
                phase=3
            if phase!=last['phase']:
                start=t
                ax,ay=px-x,py-y
            else:
                start=last['start']
                ax,ay=last['aim']
            slow=last['slow']
            if phase==0 and kind!=9:
                # Metadata uses one-based class codes. Old libraries used
                # the next entry for slow inference, preserved only for
                # archived replay comparisons with their nine-class table.
                base=BASE_SPEED[kind if limit==9 else kind-1]
                if abs(speed-base)<4 or abs(speed-.8*base)<4:
                    slow=base-speed
            slashes=context.get('slash_count',0)
            warning=t if slashes and not last['slashes'] else last['warning']
            row=dict(time=t,name=name,kind=kind,wave=w,player=(px,py),position=(x,y),
                     velocity=(vx,vy),phase=phase,start=start,aim=(ax,ay),slow=slow,
                     dash=last['dash'] or phase==2,slashes=slashes,warning=warning)
            states[key]=row
            yield row


def metadata(track,slot,max_hp):
    from v4.combat_base import _hash_pair
    t=track['time']
    age=round((t-track['start'])*.024)
    since=round((t-track['warning'])*.024) if track['warning']>=0 else -1
    return [slot+1,track['kind'],max_hp,track['phase'],age,track['slow'],
            *track['aim'],int(track['dash']),since,*_hash_pair(track['name'])]


def annotate(combat,decisions,*,limit=len(KINDS)):
    """Keep distant bosses even when a crowd occupies the nearest 12 places."""
    by_wave=defaultdict(list)
    for row in tracks(decisions,limit=limit):
        by_wave[row['wave']].append(row)
    cursor=defaultdict(int)
    latest={}
    for row in combat:
        w=row['wave']
        rows=by_wave[w]
        while cursor[w]<len(rows) and rows[cursor[w]]['time']<=row['time']:
            r=rows[cursor[w]]
            latest[w,r['name']]=r
            cursor[w]+=1
        if not row.get('elites'):
            continue
        meta=[]
        nearby=row['nearby'][:12]
        protected={obj['runtime_id'] for obj in row['elites']}
        for elite in row['elites'][:2]:
            name=elite['id']
            tr=latest.get((w,name))
            if not tr or row['time']-tr['time']>125:
                continue
            slot=next((i for i,e in enumerate(nearby) if e['runtime_id']==elite['runtime_id']),None)
            if slot is None:
                x,y=tr['position']
                vx,vy=tr['velocity']
                if len(nearby)==12:
                    nearby.pop(max(i for i,e in enumerate(nearby) if e['runtime_id'] not in protected))
                slot=len(nearby)
                nearby.append(dict(id=name,runtime_id=elite['runtime_id'],dx=x-row['x'],dy=y-row['y'],
                                   vx=vx,vy=vy,hp=elite['hp'],radius=RADII.get(name,40),
                                   hit=elite.get('hit') or (w+6 if w<=12 else 2*w+1)))
            meta.append((tr,elite))
        row['nearby']=nearby
        # Appending a second off-screen boss can displace a lesser enemy
        # and move the earlier boss one slot to the left.
        slots={e['runtime_id']:i for i,e in enumerate(nearby)}
        row['_elite']=[metadata(tr,slots[e['runtime_id']],e['max_hp']) for tr,e in meta]


def extend(row,values):
    result=np.zeros(195+2*WIDTH+80,np.float32)
    result[:195]=values
    for j,data in enumerate(row.get('_elite',())):
        result[195+j*WIDTH:195+(j+1)*WIDTH]=data
    for j,shape in enumerate(row.get('attack_shapes',())[:10]):
        result[219+8*j:227+8*j]=shape
    return result
