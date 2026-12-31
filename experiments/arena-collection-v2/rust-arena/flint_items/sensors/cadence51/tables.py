"""Extract only numeric mechanics from the local Crash Zone resources."""
import re
def extract(res,ids,cpp):
    get=res.scene_text
    def fields(k):
        s=get(k)
        p=dict(re.findall(r'^(\w+) = (.*)$',s,re.M))
        p['refs']={n:path for path,n in re.findall(r'\[ext_resource path="([^"]+)" type="[^"]+" id=(\d+)',s)}
        return p
    def seq(p,key):
        return [p['refs'][n] for n in re.findall(r'ExtResource\( (\d+) \)',p.get(key,''))]
    def unit(k):
        p=fields(k)
        name=seq(p,'unit_scene')[0].rsplit('/',1)[1][:-5]
        if name=='tree':return None
        assert name in ids,name
        return [name,int(p['min_number']),int(p['max_number']),float(p['spawn_chance'])]
    def group(k):
        p=fields(k)
        if not int(p['min_difficulty'])<=5<=int(p['max_difficulty']) or p.get('is_boss')=='true':return
        us=[unit(j) for j in seq(p,'wave_units_data') if j in res.files]
        us=[x for x in us if x]
        if not us:return
        return dict(units=us,chance=float(p['spawn_chance']),
            timing=[int(p[x]) for x in ('spawn_timing','repeating','repeating_interval','reduce_repeating_interval','min_repeating_interval')],
            first=int(p['min_wave']),last=int(p['max_wave']),edge=p['spawn_edge_of_map']=='true',
            no_horde=p.get('prevent_if_horde')=='true',no_elite=p.get('prevent_if_elite')=='true')
    root='res://zones/zone_1_crash/'
    waves={}
    for w in range(1,21):
        p=fields(root+f'{w:03}/wave_{w}.tres')
        waves[w]=dict(duration=int(p['wave_duration']),limit=int(p['max_enemies']),
            groups=list(filter(None,map(group,seq(p,'groups_data')))))
    for name in ['hordes','all']:
        files=sorted(k for k in res.files if k.startswith(root+'000_'+name+'/group') and k.endswith('.tres'))
        waves[name]=list(filter(None,map(group,files)))
    shoot=get('res://entities/units/enemies/attack_behaviors/shoot.tres')
    times=re.search(r'tracks/2/keys = .*?"times": PoolRealArray\( ([^)]*)\)',shoot,re.S)
    assert '"method": "shoot"' in shoot
    release=float(times[1].split(',')[-1])
    gold=[];wind=[];cd=[];base_range=[]
    for n in ids:
        k,=[k for k in res.files if '/crash_zone/' in k and k.endswith('/'+n+'/'+n+'.tscn')]
        stats=fields(k[:-5]+('' if n=='evil_mob' else '_stats')+'.tres')
        gold.append(int(stats['value']))
        block=next((b for b in re.split(r'\n(?=\[)',get(k)) if 'projectile_speed =' in b),'')
        speed=float(dict(re.findall(r'^(\w+) = (.*)$',block,re.M)).get('attack_anim_speed',1))
        wind.append(release/speed if block else 0.)
    for i in range(1,5):
        p=fields('res://weapons/melee/ghost_flint/'+str(i)+'/ghost_flint'+('' if i==1 else '_'+str(i))+'_stats.tres')
        cd.append(int(p['cooldown']));base_range.append(int(p['max_range']))
    assert cd==[40,36,31,27] and release==.8
    header=''.join('constexpr double '+key+'[]='+cpp(row)+';\n' for key,row in
        [('GOLD',gold),('WINDUP',wind),('FLINT_CD',cd),('FLINT_RANGE',base_range)])
    assert {waves[i]['limit'] for i in range(1,21)}=={100}
    header+='constexpr int ROSTER_LIMIT=100;\n'
    # Estimate a horde's relative material budget from the native groups.
    # This is a ratio of expected value, not a cap on realized income.
    rewards=dict(zip(ids,gold))
    def budget(group,w):
        if not group['first']<=w<=group['last'] or group['no_horde']:return 0.
        t,repeats,step,dec,limit=group['timing']
        value=0
        for _ in range(max(1,repeats+1)):
            if t+1>=waves[w]['duration']:break
            value+=group['chance']*sum(.5*(lo+hi)*chance*rewards[n] for n,lo,hi,chance in group['units'])
            t+=step
            step=max(limit,step-dec)
        return value
    horde=[1.]*21
    for w in (11,12,14,15):
        base=sum(budget(g,w) for g in waves[w]['groups'])
        extra=sum(budget(g,w) for g in waves['hordes'])
        assert base>0 and extra>0
        horde[w]=base/(base+extra)
    header+='constexpr double HORDE_GOLD[]='+cpp(horde)+';\n'
    return header,dict(waves=waves,horde_gold=horde,gold=dict(zip(ids,gold)),wind=dict(zip(ids,wind)),cooldowns=cd,ranges=base_range)
