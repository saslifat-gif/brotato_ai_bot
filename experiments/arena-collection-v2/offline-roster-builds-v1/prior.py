"""Character-specific offer priorities combined with learned scores."""
def rank(m,ids,logits,profile):
    b=m.build;s=b.effective();w=m.wave;cash=b.cash;n=len(b.weapons)
    up=m.phase=='upgrade';free=m.phase!='shop';melee=b.trait in (4,6)
    early=max(0,13-w);full=n==b.limit
    hp=s['max_hp'];armor=s['armor'];drain=s['lifesteal']
    val=dict(harvesting=early*1.55,xp_gain=early*.55,items_price=-early*2.8,free_rerolls=early*15,
        max_hp=23 if hp<40 else 15 if hp<70 else 9,armor=65 if armor<12 else 43,
        hp_regeneration=10,lifesteal=80 if drain<8 else 49 if drain<15 else 19,
        attack_speed=16 if s['attack_speed']<35 else 8,crit_chance=6,
        ranged_damage=0 if melee else (80 if s['ranged_damage']<10 else 42),
        melee_damage=36 if melee else 0,range=1.2 if s['range']<100 else .42,
        dodge=8 if s['dodge']<50 else 2,speed=29 if s['speed']<18 else 15 if s['speed']<35 else 6,
        percent_damage=6,luck=2,pickup_range=1.7,number_of_enemies=-12,piercing=160 if not s['piercing'] and not melee else 0)
    if profile=='bull':
        val.update(armor=77,hp_regeneration=44 if s['hp_regeneration']<50 else 17,drain=230,explosion_size=6,explosion_damage=5,
            ranged_damage=21,melee_damage=21,elemental_damage=21,attack_speed=0,lifesteal=0,dodge=5,range=0,piercing=0,max_hp=21)
    if profile=='soldier':val.update(range=1.75,crit_chance=8,attack_speed=13,lifesteal=76 if drain<14 else 25)
    if profile=='lucky':val.update(luck=11,attack_speed=23 if s['attack_speed']<0 else 12,percent_damage=9,pickup_range=3.5)
    if profile=='streamer':val.update(structures=130,armor=50,lifesteal=88 if drain<15 else 21,speed=30 if s['speed']<22 else 10)
    if profile=='sick':val.update(hp_regeneration=0,lifesteal=4,ranged_damage=79 if s['ranged_damage']<12 else 39,armor=71)
    if profile=='mutant':val.update(xp_gain=early*1.25,items_price=-early*4,hp_regeneration=15)
    if profile=='well_rounded':val.update(harvesting=early*2.25,max_hp=25 if hp<60 else 13)
    if profile=='apprentice':val.update(max_hp=60 if hp<27 else 31 if hp<50 else 15,dodge=18 if s['dodge']<55 else 2,
        crit_chance=9,range=1.75,ranged_damage=12,piercing=210 if not s['piercing'] else 0)
    if profile=='multitasker':val.update(percent_damage=15,attack_speed=23,melee_damage=18)
    if profile=='loud':val.update(melee_damage=51,attack_speed=17 if s['attack_speed']<35 else 2,crit_chance=10,armor=85)
    if profile in ('lucky','streamer','loud'):
        val['speed']=49 if s['speed']<30 else 23 if s['speed']<50 else 7
        val['armor']=78 if s['armor']<11 else 40
        if profile=='lucky':val.update(attack_speed=32 if s['attack_speed']<0 else 17,luck=14)
        if profile=='loud':val.update(melee_damage=68,max_hp=29 if hp<45 else 16)
    if profile in ('lucky','streamer'):
        val.update(attack_speed=46 if s['attack_speed']<0 else 19,armor=63,
            speed=41 if s['speed']<27 else 15,ranged_damage=92 if s['ranged_damage']<14 else 42)
    reserve=75 if profile=='streamer' and 2<=w<=7 and n>=3 else 0
    spend=max(0,min(1,(cash-130)/480))*max(0,min(1,(w-10)/4)) if w<19 else 1
    scores=[]
    for j,i in enumerate(ids):
        v=0
        if i==4:
            if up:v=86-2.5*m.fee if m.paid<3 and cash>=m.fee+40+reserve else -1000
            else:
                v=1.45*((22 if w<7 else 39)+42*spend-m.fee)
                if m.paid>=7 or (m.fee and cash-m.fee<max(reserve,22 if not full else 52)):v=-1000
        elif i!=5:
            c=m.cards[i]
            if c['weapon']:v=510+90*c['tier'] if not full else 89+70*c['tier']
            else:
                v=sum(val.get(k,0)*v for k,v in c['delta'].items())
                if not full and not free and w<6:v-=68
                if not free and v<=0:v=-900
            if not free:
                price=m.cost(c)
                v-=price*(1.08 if w<7 else .75 if w<14 else .51)*(1-.85*spend)
                if cash-price<reserve and not c['weapon']:v=-1000
            elif not up:v-=.35*c['base']
        scores.append(v+3*float(logits[j]))
    return ids[max(range(len(ids)),key=scores.__getitem__)]
