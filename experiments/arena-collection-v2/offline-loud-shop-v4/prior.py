"""Soft planning features, in material-equivalent units. Never determine legality."""
from math import sqrt


def value(menu,card):
    b=menu.build; s=b.effective(); w=menu.wave; d=card['delta']
    n=len(b.weapons); hp=s['max_hp']; life=s['lifesteal']; armor=s['armor']
    if card['weapon']:
        return 400+100*card['tier'] if n<6 else 1.37*(54+33*card['tier']+22*(card['tier']==2))
    # Estimate the remaining value of economy, capped health and healing.
    eco=max(0,14-w)*1.48
    price=dict(harvesting=eco*1.4,xp_gain=eco*.46,items_price=-eco*2.4,free_rerolls=eco*14,
        max_hp=1.21*(18 if hp<39 else 12 if hp<60 else 7),
        armor=1.21*(51 if armor<8 else 38 if armor<15 else 23),
        dodge=1.21*(6 if s['dodge']<40 else 3 if s['dodge']<60 else .2),
        hp_regeneration=1.21*(9 if life<8 else 5),lifesteal=1.55*(57 if life<6 else 39 if life<11 else 14 if life<16 else 5),
        ranged_damage=1.37*(75 if s['ranged_damage']<5 else 57 if s['ranged_damage']<11 else 34 if s['ranged_damage']<16 else 16),
        percent_damage=1.37*(6 if s['percent_damage']<25 else 4),
        attack_speed=1.37*(15 if s['attack_speed']<1 else 12.2 if s['attack_speed']<34 else 1 if s['attack_speed']<40 else .2),
        speed=2.15*(19 if s['speed']<20 else 12 if s['speed']<36 else 6 if s['speed']<48 else 2.5),
        number_of_enemies=-25,crit_chance=2.74,range=.55,luck=1,pickup_range=1.4,hp_start_next_wave=8)
    surplus=urgency(menu)
    for k,factor in [('max_hp',.55 if hp<80 else .15),('armor',.42 if armor<16 else .15),('dodge',.7),('hp_regeneration',.4)]:
        price[k]*=1+surplus*factor
    if s['torture']:price['lifesteal']=price['hp_regeneration']=0
    gain=sum(price.get(k,0)*v for k,v in d.items())
    effective_hp=max(1,min(b.hp_cap,b.stats['max_hp']+d['max_hp']))-hp
    gain+=price['max_hp']*(effective_hp-d['max_hp'])
    if 'hp_cap' in d:
        # Estimate HP forfeited to future level gains and purchases. A cap
        # on a mature tank is substantially cheaper than an early cap.
        missed=min(4.5*(19-w),max(0,93-hp))
        gain-=missed*(9+max(0,70-hp)*.28)
    regen=max(0,s['hp_regeneration']+1.25)/11.25
    sustain=s['torture'] or (regen+min(10,max(0,life)*n*.09))
    if d['torture']:gain+=85*(d['torture']-sustain)-8*(19-w)
    if d['lose_hp_per_second']:gain-=d['lose_hp_per_second']*(95+350/(1+sustain)+max(0,45-hp)*13)
    for boundary in (1,34):
        gain+=103*((s['attack_speed']+d['attack_speed']>=boundary)-(s['attack_speed']>=boundary))
    if d['ranged_damage']>0 and s['ranged_damage']<5 and w<9:gain+=38
    if d['harvesting']>0 and w<=6:gain+=28
    if menu.phase=='shop' and n<6 and w<=4:gain-=40 if d['harvesting']>0 else 90
    return gain


def urgency(m):
    if m.phase!='shop' or m.wave<12:return 0.
    if m.wave>=19:return 1.
    return min(1.,max(0.,(m.build.cash-60-18*(18-m.wave))/480.))*min(1.,(m.wave-10)/4.)


def scores(m):
    w=m.wave; b=m.build; n=len(b.weapons); cash=b.cash; spare=urgency(m)
    price_weight=(1.12 if w<8 else .85 if w<12 else .66 if w<18 else .24)*(1-.86*spare)
    values={4:0.,5:0.}
    if m.phase=='upgrade':
        values[4]=1.6*((65 if w<=4 else 88 if w<=9 else 110)-2.2*m.fee)-50*max(0,m.paid-2)
    elif m.phase=='shop':
        reserve=22 if n<6 else (29+w if w<9 else 18+2*w)
        values[4]=1.6*((16 if w<5 else 26 if w<10 else 38)-m.fee+46*spare)-35*max(0,m.paid-6)
        if m.fee:values[4]-=max(0,reserve+m.fee-cash)*3
    else:values[5]=m.cards[0]['base']*.38
    held=sum(bool(c and c['locked']) for c in m.cards)
    for i,c in enumerate(m.cards):
        if not c:continue
        values[i]=value(m,c)-m.cost(c)*price_weight
        # Holding an offer has a cost: fewer replacements on the next page.
        wait=m.cost(c)>cash or not b.legal(c)
        worth=min(125,values[i]*.44)-24-28*held if wait and w<19 else -65
        if c['locked']:worth=32-min(110,values[i]*.45) if wait else -72
        toggles=sum(e['card']==c['id'] and e['role'] in ('lock','unlock') for e in m.events)
        values[6+i]=worth-90*toggles
    for i,(_,tier) in enumerate(b.weapons):
        # Compare the cost of sacrificing a barrel with a specific replacement.
        refund=b.refund(i,w)
        blocked=[c for c in m.cards if c and c['weapon'] and not b.legal(c)]
        best=max((c['tier'] for c in blocked if m.cost(c)<=cash),default=-1)
        swap=max((c['tier'] for c in blocked if m.cost(c)<=cash+refund),default=-1)
        values[10+i]=62+41*(best-tier) if best>=0 else -130-30*tier
        values[16+i]=34*(swap-tier)-63 if swap>tier else -170-38*tier
    return values
