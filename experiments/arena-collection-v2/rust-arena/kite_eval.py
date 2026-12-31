"""Prospective paired test of a speed-and-sustain v4 hybrid; no weight updates."""
import joint_push as j
from joint_push import e, g, pv, torch, deepcopy, HERE, sha, save
from pathlib import Path
import sys

def sustain(m):
    b=m.build
    s=b.effective()
    w=m.wave
    raw=j.prior(m)
    if m.phase=='shop' and w<=5 and len(b.weapons)<6:
        return j.firepower(m)
    for i,c in enumerate(m.cards):
        if not c:continue
        d=c['delta']
        if c['weapon']:
            if len(b.weapons)==6:raw[i]-=38
            continue
        if w<4:continue
        price=m.cost(c)
        # Avoid trading away sustain while chasing DPS. Reward cheap movement
        # and critical speed thresholds for late Pursuers; never grant stats.
        extra=0.
        if s['speed']<85:
            extra+=d['speed']*(36 if s['speed']<68 else 17)
        if s['lifesteal']<14 and not s['torture']:
            extra+=d['lifesteal']*32
        if s['armor']<11:
            extra+=d['armor']*28
        if w<=9:
            extra+=d['harvesting']*(11-w)*1.75-d['items_price']*18
        if 'hp_cap' in d:extra-=110 if b.hp<58 else 0
        if d['torture'] and s['lifesteal']>=8:extra-=180
        if w>=10:
            extra-=d['number_of_enemies']*14
        raw[i]+=extra
    return raw

def settings(m):
    for w in range(3,20):
        if w in [14,19]:continue
        a=m.styles[w]
        a[3]=max(5.5,a[3])
        a[1]=max(2.8,a[1])
        if w<8:a[2]=4.5
        elif w in [11,15]:a[:]=[4.8,3,11,7,1,.68]
        elif w==17:a[:]=[1.5,3,30,8,1,.82]
        else:a[2]=max(a[2],6)

def main():
    e.OUT=HERE/'runs/v4-kite-82530001'
    e.OUT.mkdir(exist_ok=False)
    e.TEST=82530001
    torch.manual_seed(e.TEST)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pins=g.run.check()
    config=g.read(j.BASE/'config.json')
    assert config['pins']==pins and config['arena']==sha(Path(g.lib._name))
    assert config['profile']==sha(HERE/'profile.json')
    candidate=HERE/'runs/v4-push-82410001/candidate'
    hashes=g.read(candidate/'training.json')['hashes']
    g.read_profile=g.read(HERE/'profile.json')['waves']
    m=g.move.Movement()
    models=[deepcopy(v) for v in (m.model,m.jepa,m.refiner)]+[pv.make_net(g.move.Shop().net)]
    special=tuple(deepcopy(v).cuda().eval().requires_grad_(False) for v in m.pursuit)
    e.load(models,candidate,hashes)
    for net in models:net.cuda().eval().requires_grad_(False)
    print('\nSUSTAIN TEST | same Rust physics, prices and market | speed + recovery vs supplied v4')
    pv.scores=sustain
    styles={k:v.copy() for k,v in m.styles.items()}
    settings(m)
    save(e.OUT/'config.json',dict(parent=hashes,arena=config['arena'],profile=config['profile'],
         pins=pins,prior=sha(Path(__file__)),styles={k:v.tolist() for k,v in m.styles.items()},
         test=[e.TEST,e.TEST+63],frozen17=True,fallback=False))
    with g.planners(m,pins,12) as owners:
        _,trial=e.campaign('sustain',64,models,special,owners)
        pv.scores=j.prior
        for k,v in styles.items():m.styles[k][:]=v
        e.load(models,e.SUPPLIED/'trained',config['v4'])
        _,base=e.campaign('supplied',64,models,special,owners)
    assert g.run.check()==pins
    pairs=list(zip(base['records'],trial['records']))
    assert all(x['seed']==y['seed'] for x,y in pairs)
    gain=sum(not x['win'] and y['win'] for x,y in pairs)
    loss=sum(x['win'] and not y['win'] for x,y in pairs)
    result=dict(gain=gain,loss=loss,supplied=base['clears'],candidate=trial['clears'],target=58,met=trial['clears']>=58)
    save(e.OUT/'comparison.json',result)
    print('FINAL 1-20 |',result,'| offline only')
if __name__=='__main__':main()
