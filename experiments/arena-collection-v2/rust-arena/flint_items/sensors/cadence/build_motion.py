"""Generate movement constants from numeric resources in the isolated install."""
import json,sys,subprocess,re,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
BASE=D.parent/'volumes'
OUT=D.parents[2]/'target/cadence9081'
sys.path.insert(0,str(BASE))
import scene_shapes as resources

def value(s,key,default=None):
    m=re.search('^'+key+r' = (-?[\d.]+)$',s,re.M)
    if not m:
        if default is None:raise ValueError(key)
        return default
    return float(m[1])
def cpp(v):return '{'+','.join(map(str,v))+'}'
def parse():
    ids=list(json.loads((BASE/'geometry.json').read_bytes())['data']['enemies'])
    ids+=['monk','gargoyle']
    duration=value(resources.scene_text('res://entities/units/enemies/attack_behaviors/enemy_charge_prep_animation.tres'),'length')
    stats={}
    scenes={}
    methods=dict(target_rand_pos='Wander',target_rand_pos_around_player='Waypoint',
                 follow_rand_pos_around_player='Orbit',stay_in_range_from_player='StandOff')
    for name in ids:
        f,=[k for k in resources.files if '/crash_zone/' in k and k.endswith('/'+name+'/'+name+'.tscn')]
        props=resources.scene_text(f[:-5]+('' if name=='evil_mob' else '_stats')+'.tres')
        scene=scenes[name]=resources.scene_text(f)
        style='Follow'
        for code,behavior in methods.items():
            if '/'+code+'_movement_behavior.gd' in scene:style=behavior
        if name=='evil_mob':style='Wander' # outside the D5 schedule
        speed=value(props,'speed')
        if not speed:style='Fixed'
        r=value(scene,'target_range',value(scene,'range_around_player',0))
        spread=value(scene,'target_range_randomization',value(scene,'range_randomization',0))
        charge=value(scene,'charge_speed',0)
        row=dict(speed=speed,randomization=int(value(props,'speed_randomization')),style=style,
            distance=r,variation=int(spread),boostable=int('can_be_boosted = false' not in scene),
            charge=charge,trigger=value(scene,'max_range') if charge else 0,
            windup=duration/value(scene,'attack_anim_speed') if charge else 0,
            duration=value(scene,'charge_duration',0),cooldown=int(value(scene,'cooldown')) if charge else 0,
            jitter=int(value(scene,'max_cd_randomization')) if charge else 0,
            recovery=value(scene,'recovery_duration',0),walls=int('should_collide_with_borders = true' in scene))
        stats[name]=row
    b=scenes['buffer'];p=scenes['pursuer']
    assert value(b,'nb_entities_boosted_at_once')==1 and 'reset_nb_times_boosted_on_hit = true' in p
    area=resources.shape(resources.scene(next(k for k in resources.files if k.endswith('/crash_zone/basic/buffer/buffer.tscn'))),'BoostZone/BoostCollision')
    assert area[:2]==[0,0]
    extra=dict(BOOST_RADIUS=area[2],BOOST_COOLDOWN=value(b,'boost_cooldown'),BOOST_CHECK=value(b,'wait_time'),
        BOOST_SCALE=1+value(b,'speed_boost')/100,RAMP_DT=value(p,'boost_cooldown'),
        RAMP_STEP=value(p,'speed_on_boost'),RAMP_COUNT=value(p,'max_boosts'))
    assert stats['slasher_egg']['speed']==0 and len(stats)==26
    header=['enum Role {'+','.join('M_'+n for n in ids)+'};',
        'constexpr MotionSpec SPECS[] = {'+',\n'.join(cpp(x.values()) for x in stats.values())+'};',
        'static_assert(sizeof(SPECS)/sizeof(MotionSpec)==TYPES,"shape order");']
    header.extend('constexpr double '+k+'='+str(v)+';' for k,v in extra.items())
    return '\n'.join(header)+'\n',dict(stats=stats,extra=extra,inputs=resources.hashes)

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    assert sha(BASE/'dimensions.inc')==sha(D/'dimensions.inc')
    header,meta=parse()
    from tables import extract as tables
    more,meta['timing']=tables(resources,meta['stats'],cpp)
    (D/'tempo.inc').write_text(more)
    extra={}
    for n in ('monk','gargoyle'):
        f,=[k for k in resources.files if '/crash_zone/' in k and k.endswith('/'+n+'/'+n+'.tscn')]
        t=resources.scene(f)
        extra[n]=[resources.shape(t,k) for k in ('Collision','Hitbox/Collision','Hurtbox/Collision')]
    meta['extended']=extra
    orig=(BASE/'dimensions.inc').read_text().rstrip()
    assert orig.endswith('};')
    (D/'all_dims.inc').write_text(orig[:-2]+','+','.join(cpp(map(cpp,row)) for row in extra.values())+'};\n')
    from attacks import extract
    ah,meta['attacks']=extract(meta['stats'],resources,cpp)
    (D/'attack_specs.inc').write_text(ah)
    (D/'motion_specs.inc').write_text(header)
    zig=D.parents[3]/'.builder-compiler/ziglang/zig.exe'
    dll=OUT/'cadence.dll'
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-O3','-std=c++17','-fno-exceptions','-fno-rtti',
        '-ffp-contract=off','-fno-fast-math','-mfma','-shared',D/'sensors.cpp','-o',dll],cwd=OUT,check=True)
    meta.update(dll=sha(dll),sources={p.name:sha(p) for p in D.iterdir() if p.name in ('attacks.py','tables.py') or p.suffix in ('.cpp','.inc','.h')},
        geometry=sha(BASE/'geometry.json'),builder=sha(Path(__file__)))
    (OUT/'motion.json').write_text(json.dumps(meta,indent=2))
    print('Cadence DLL ready',meta['dll'])
if __name__=='__main__':main()
