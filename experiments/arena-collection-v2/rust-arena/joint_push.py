"""Second v4 trial. Keep the Rust DLL, offer generator and all victory rules fixed."""
import e2e_v4 as e
from e2e_v4 import g, torch, pv, NAMES, SUPPLIED, HERE, sha, save
from copy import deepcopy
import time

BASE=e.OUT
e.OUT=HERE/'runs/v4-push-82410001'
e.TRAIN=82410001
e.TEST=82420001
prior=pv.scores

def firepower(m):
    # Reweight only legal actions. Same cards and prices, no simulator changes.
    b=m.build
    s=b.effective()
    w=m.wave
    n=len(b.weapons)
    raw=prior(m)
    market=m.phase=='shop'
    early=market and w<=5 and n<6
    # Aggressively fill barrels before purchasing marginal passives.
    if early:
        raw[4]=155-10*m.paid if b.cash-m.fee>=e.economy.price(20,w,s['items_price']) else -55
    elif market:
        raw[4]=(55-4*m.paid if b.cash>m.fee+max(28,4*w) else -35)
        if m.free:raw[4]=65
    elif m.phase=='upgrade':
        raw[4]=max(-50,85-25*m.paid-2*m.fee)
    for j,c in enumerate(m.cards):
        if not c:continue
        d=c['delta']
        if c['weapon']:
            raw[j]=(415+10*c['tier'] if n<6 else
                    118+73*c['tier']-m.cost(c)*.48)
        else:
            score=0.
            a=s['attack_speed']
            for bound in (1,34):
                score+=100*((a+d['attack_speed']>=bound)-(a>=bound))
            score+=d['attack_speed']*(10 if a<34 else 1.0)
            score+=d['ranged_damage']*(100 if s['ranged_damage']<7 else 66 if s['ranged_damage']<17 else 44)
            score+=d['percent_damage']*(8 if w<5 else 13 if s['percent_damage']<95 else 9)
            score+=d['crit_chance']*4
            score+=d['speed']*(24 if s['speed']<20 else 16 if s['speed']<38 else 8 if s['speed']<50 else 1.)
            score+=d['armor']*(42 if s['armor']<6 else 26 if s['armor']<11 else 14)
            score+=d['dodge']*3
            score+=d['lifesteal']*(0 if s['torture'] else 62 if s['lifesteal']<7 else 34 if s['lifesteal']<11 else 4)
            score+=d['hp_regeneration']*(0 if s['torture'] else 3)
            score+=d['max_hp']*(17 if b.hp<35 else 9 if b.hp<60 else 4) if b.hp<b.hp_cap else 0
            score+=d['harvesting']*max(0,16-w)*1.15
            score+=(-d['items_price']*2.9+d['free_rerolls']*13)*max(0,17-w)
            score+=d['range']*.12+d['pickup_range']*.6+d['xp_gain']*max(0,11-w)*.3
            score-=d['number_of_enemies']*10+d['lose_hp_per_second']*850
            if 'hp_cap' in d:
                score-=max(0,48-b.hp)*19+max(0,12-w)*18
            if d['torture']:
                score+=85-30*s['lifesteal']
            price=m.cost(c)
            value=.88*score+.12*(raw[j]+price)-price*(.90 if w<9 else .60 if w<16 else .37)
            if early and m.paid<6:
                value-=155 if n<4 else 87
            raw[j]=value
        if market and not c['locked'] and not b.legal(c):
            raw[j+6]=min(raw[j+6],-30.)
    if market:
        for i in range(n):
            raw[16+i]-=100
            if n<6:raw[10+i]-=130
    return raw

def configure(m):
    for w in range(3,17):
        if w in (14,):continue
        style=m.styles[w]
        style[1]=max(style[1],2.8)
        style[2]=max(style[2],4.5 if w<8 else 7)
        style[3]=max(style[3],5.5)

def main():
    e.OUT.mkdir(exist_ok=False)
    t=time.monotonic()
    torch.manual_seed(82410001)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pins=g.run.check()
    config=g.read(BASE/'config.json')
    assert config['pins']==pins and config['arena']==sha(e.Path(g.lib._name))
    assert config['profile']==sha(HERE/'profile.json')
    before=g.read(BASE/'candidate/training.json')['hashes']
    g.read_profile=g.read(HERE/'profile.json')['waves']
    m=g.move.Movement()
    models=[deepcopy(v) for v in (m.model,m.jepa,m.refiner)]+[pv.make_net(g.move.Shop().net)]
    special=tuple(deepcopy(v).cuda().eval().requires_grad_(False) for v in m.pursuit)
    e.load(models,BASE/'candidate',before)
    for net in models:net.cuda().eval().requires_grad_(False)
    assert sum(p.numel() for p in models[-1].parameters())<1000000
    print('\nRUST E2E - 90% ATTEMPT | Target 58/64 full clears. Fresh seeds, same D5 rules.')
    print('Hybrid v4: faster SMG purchases, damage scaling, stronger crowd avoidance.')
    pv.scores=firepower
    configure(m)
    save(e.OUT/'config.json',dict(parent=before,arena=config['arena'],profile=config['profile'],
         pins=pins,prior=sha(e.Path(__file__)),styles={k:v.tolist() for k,v in m.styles.items()},
         train=[e.TRAIN,e.TRAIN+95],test=[e.TEST,e.TEST+63],frozen17=True,fallback=False))
    with g.planners(m,pins,12) as owners:
        games,_=e.campaign('train',96,models,special,owners)
        meta=e.learn(games,models)
        del games
        _,candidate=e.campaign('push',64,models,special,owners)
        pv.scores=prior
        m2=g.move.Movement()
        for k,v in m2.styles.items():m.styles[k][:]=v
        e.load(models,SUPPLIED/'trained',config['v4'])
        _,base=e.campaign('supplied',64,models,special,owners)
    assert g.run.check()==pins
    pairs=list(zip(base['records'],candidate['records']))
    assert all(x['seed']==y['seed'] for x,y in pairs)
    gain=sum(not x['win'] and y['win'] for x,y in pairs)
    loss=sum(x['win'] and not y['win'] for x,y in pairs)
    save(e.OUT/'comparison.json',dict(gain=gain,loss=loss,elapsed=time.monotonic()-t,
        supplied=base['clears'],candidate=candidate['clears'],target=58,met=candidate['clears']>=58))
    print(f"FINAL: supplied {base['clears']}/64, hybrid retrained {candidate['clears']}/64 ({100*candidate['clears']/64:.1f}%).")
    print(f"Matched changes: +{gain} / -{loss}. No deployment. Offline only.")
if __name__=='__main__':main()
