"""Additional offline state after the legacy 299-float Streamer row."""
import numpy as np
from tools.launch import bull_continuous as sim
from tools.launch.streamer_elites import extend

GUNS=299
RESERVE=GUNS+1+6*4
COINS=RESERVE+2+60*8
EXTRA_SHAPES=COINS+28*3
EFFECTS=EXTRA_SHAPES+22*8
TOWERS=EFFECTS+3
HORDE=TOWERS+1+8*2
ROSTER=HORDE+1
BAG=ROSTER+1
PICKUP=BAG+1
WIDTH=PICKUP+2
PICKUP_EFFECTS=('instant_gold_attracting','pickup_range')
PROXY={**sim.TYPES,'horned_charger':1,'pursuer':2,'tentacle':3,
       'fly':7,'junkie':7,'croc':4,'predator':4,'invoker':3}


def pack(row,values):
    """Keep the original prefix so archived libraries can replay the same rows."""
    out=np.zeros(WIDTH,np.float32)
    out[:GUNS]=extend(row,values)
    out[ROSTER]=max(0,(row.get('roster_count') or 0)-(row.get('pending_removal') or 0))
    out[BAG]=row.get('_bag',0)
    for i,shape in enumerate(row.get('attack_shapes',())[10:32]):
        offset=EXTRA_SHAPES+8*i
        out[offset:offset+8]=shape
    weapons=row['weapons'][:6]
    out[GUNS]=len(weapons)
    out[EFFECTS+1]=min((g.get('piercing',0) for g in weapons),default=0)
    towers=row.get('_healing_positions',row.get('tower_offsets',()))[:8]
    out[TOWERS]=len(towers)
    for i,(x,y) in enumerate(towers):
        out[TOWERS+1+2*i:TOWERS+3+2*i]=x,y
    for i,g in enumerate(weapons):
        factor=1 if row['stats']['attack_speed']>=30 else 1.4
        damage=g['damage']*(1+(g.get('crit_damage',2)-1)*g['crit_chance'])*factor
        period=max(1,g['cooldown_duration'])*sim.HZ/(60*factor)
        out[300+4*i:304+4*i]=(damage/max(1,values[11]),period,
                               g['cooldown_remaining']*sim.HZ/60,0)
    # Tracked elites can be outside the original nearby group. Never add
    # them twice, even if they are also in the distant diagnostic record.
    present={e.get('runtime_id') for e in row['nearby']}
    actors=[a for a in row.get('reserve',()) if a[0] not in present][:60]
    materials=row.get('material_field',row['nearby_materials'])[:32]
    out[RESERVE:RESERVE+2]=len(actors),max(0,len(materials)-4)
    for i,(_,kind,x,y,vx,vy,hp,r,hit) in enumerate(actors):
        offset=RESERVE+2+i*8
        out[offset:offset+8]=x,y,vx,vy,hp or 1,r or 16,hit or 7,PROXY.get(kind,0)
    for i,(x,y,value) in enumerate(materials):
        offset=180+i*3 if i<4 else COINS+(i-4)*3
        out[offset:offset+3]=x,y,value
    out[15]=min(4,len(materials))
    if not np.isfinite(out).all():
        raise ValueError('Invalid Streamer snapshot')
    return out


def tiers(rows,levels):
    rows[...,193]=sum(levels)/len(levels)
    if rows.shape[-1]>=EFFECTS:
        rows[...,303:324:4]=list(levels)+[0]*(6-len(levels))


def slow_at_exit(shop):
    return {r['wave']['number']+1:sum(e['value'] for item in r['build'].get('items',())
                    for e in item.get('effects',()) if e.get('key')=='remove_speed')
            for r in shop if r.get('phase')=='shop' and r.get('selected_role')=='next_wave'}


def healing_at_exit(shop):
    return {r['wave']['number']+1:sum(item.get('id')=='item_turret_healing'
                                     for item in r['build'].get('items',()))
            for r in shop if r.get('phase')=='shop' and r.get('selected_role')=='next_wave'}


def pickup_at_exit(shop):
    return {r['wave']['number']+1:tuple(sum(e['value'] for item in r['build'].get('items',())
                       for e in item.get('effects',()) if e.get('key')==name)
                       for name in PICKUP_EFFECTS)
            for r in shop if r.get('phase')=='shop' and r.get('selected_role')=='next_wave'}


def healing_positions(combat,overlaps):
    """Select plausible healers using only contacts through each snapshot."""
    from collections import defaultdict,deque
    hits=defaultdict(deque)
    for e in overlaps:
        if any('bullet_turret_healing' in c.get('id','') for c in e.get('contacts',())):
            hits[e['wave']].append((e['tick'],e['start_ms']))
    prior=None
    locations=[]
    for r in combat:
        if prior is None or prior['wave']!=r['wave']:
            locations=[]
            prior=r
        pending=hits[r['wave']]
        while pending and pending[0][0]<=r['tick']:
            _,ms=pending.popleft()
            if prior['time']<=ms<=r['time']:
                t=(ms-prior['time'])/max(1,r['time']-prior['time'])
                locations.append(tuple(prior[k]+t*(r[k]-prior[k]) for k in ('x','y')))
        towers=r.get('tower_offsets',())
        if locations and len(towers)>1:
            def cost(offset):
                x,y=r['x']+offset[0],r['y']+offset[1]
                return sum((x-px)**2+(y-py)**2 for px,py in locations)
            r['_healing_positions']=[min(towers,key=cost)]
        prior=r
