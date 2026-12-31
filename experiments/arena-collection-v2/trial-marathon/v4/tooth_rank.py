PROFILES={'harvest':(4,9,1.18,1,.90),'brawl':(10,4,.93,1.06,1.16),'tank':(6,7,1.7,1.48,1),'sustain':(7,6,1.22,1.1,1.44)}
def rank(m,ids,logits,style):
    assert style=='brawl'
    b=m.build;s=b.effective();w=m.wave;cash=b.cash
    n=len(b.weapons);free=m.phase!='shop';up=m.phase=='upgrade'
    _,_,hp,defense,life=PROFILES[style]
    eco=max(0,13-w)
    value=dict(max_hp=hp*(21 if s['max_hp']<90 else 13),armor=defense*(64 if s['armor']<14 else 35),
       melee_damage=21,lifesteal=life*(53 if s['lifesteal']<28 else 33),
       hp_regeneration=life*(16 if s['hp_regeneration']<28 else 8),
       speed=26 if s['speed']<17 else 11 if s['speed']<30 else 3,
       attack_speed=13 if s['attack_speed']<55 else 7,crit_chance=5,percent_damage=2,
       dodge=defense*(4 if s['dodge']<30 else 1),range=1.35,harvesting=eco*1.5,
       xp_gain=eco*.4,luck=1,pickup_range=1.8,items_price=-eco*2.5,enemy_health=-7,
       free_rerolls=eco*14,number_of_enemies=-8,hp_start_next_wave=.3)
    spend=max(0,min(1,(cash-140)/380))*max(0,min(1,(w-10)/4))
    scores=[]
    for j,i in enumerate(ids):
        if i==5:v=0
        elif i==4:
            if up:v=70-m.fee*2.6 if m.paid<3 and cash>m.fee+40 else -1000
            else:
                v=(24 if w<8 else 42)+spend*40-m.fee*1.15
                if m.paid>=7 or cash-m.fee<(21 if n<6 else 40):v=-1000
        else:
            c=m.cards[i]
            if c['weapon']:v=(510+80*c['tier'] if n<6 else 110+65*c['tier'])
            else:
                v=sum(value.get(k,0)*a for k,a in c['delta'].items())
                if c['id']=='item_sad_tomato':v+=235 if s['max_hp']>=42 else -350
                if n<6 and not free and w<6:v-=115
                if not free and v<=0:v=-999
            if not free:v-=m.cost(c)*(1 if w<8 else .69 if w<16 else .36)*(1-.8*spend)
            elif not up:v-=c['base']*.3
        scores.append(v+3.5*float(logits[j]))
    return ids[max(range(len(ids)),key=scores.__getitem__)]
