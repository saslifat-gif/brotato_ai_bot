"""Local numeric extraction. Do not distribute game resources."""
import re
def extract(ids,res,cpp):
    rows={}
    for name in ids:
        f,=[k for k in res.files if '/crash_zone/' in k and k.endswith('/'+name+'/'+name+'.tscn')]
        def parse(s):return {k:float(v) for k,v in re.findall(r'^(\w+) = ([0-9.e+-]+)$',s,re.M)}
        stats=parse(res.scene_text(f[:-5]+('' if name=='evil_mob' else '_stats')+'.tres'))
        row=[stats[k] for k in ('health','health_increase_each_wave','damage','damage_increase_each_wave')]
        scenes=res.scene_text(f)
        blocks=[parse(b) for b in re.split(r'\n(?=\[)',scenes) if 'projectile_speed =' in b]
        if name=='buffer':
            b=parse(scenes)
            assert b['hp_boost']==150 and b['damage_boost']==25
        p=next((b for b in blocks if 'damage' in b),{})
        if name=='monk':p=dict(blocks[0],damage=1,initial_cooldown=90,min_range=0,max_range=2200,attack_anim_speed=1.)
        if name=='predator':p=dict(blocks[0],damage=1,initial_cooldown=120,number_projectiles=16)
        row+=[p.get(k,0) for k in ('projectile_speed','damage','damage_increase_each_wave','initial_cooldown','cooldown','max_cd_randomization','min_range','max_range','number_projectiles','projectile_spread','projectile_spawn_spread')]
        rows[name]=row
    assert rows['spitter'][4]==600 and rows['junkie'][4]==500
    return 'constexpr AttackSpec ATTACKS[] = {'+',\n'.join(cpp(x) for x in rows.values())+'};\n',rows
