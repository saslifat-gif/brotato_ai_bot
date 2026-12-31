"""Sick SMG 1897: guide prior on the frozen Sick shop model, D5 waves 1–20."""
URL='https://brotato-builds.com/build/Sick/1897f893-d0fc-4ecc-acbd-ed89200463d1'
AVOID={'item_butterfly','item_whetstone','item_bat','item_blood_leech','item_medikit',
       'item_torture','item_weird_ghost','item_blood_donation','item_bloody_hand',
       'item_sad_tomato','item_handcuffs','item_shackles','item_estys_couch'}
CORE=('baby_with_a_beard','metal_plate','leather_vest','sharp_bullet','community_support')
STATS=('max_hp','ranged_damage','attack_speed','armor','dodge','speed','lifesteal','hp_regeneration','piercing')
def rate(m,c,guard=False):
    b=m.build;s=b.effective();w=m.wave
    key=c['id'];d=c['delta'];free=m.phase!='shop';n=len(b.weapons)
    if c['weapon']:
        # Filling a slot beats merging. At six, shop auto-merges matching tiers.
        if n<6:return 1000+80*c['tier']
        return (335 if c['tier']==0 else 245+90*c['tier'])
    if key in AVOID or (c['kind']=='upgrade' and (d['hp_regeneration']>0 or d['lifesteal']>0)):return -5000
    if s['max_hp']+d['max_hp']<12 or d['lose_hp_per_second']>0:return -5000
    if d['piercing'] and s['piercing']>=4:return -5000
    val=dict(ranged_damage=128 if w<=6 or s['ranged_damage']<12 else 82 if w<14 else 55,
        attack_speed=13 if w<=6 else 17 if w<=13 else 21,
        armor=89 if s['armor']<min(15,w+3) else 42,
        max_hp=20 if s['max_hp']<27+2*w else 10,
        percent_damage=6 if w<8 else 9,crit_chance=4,range=.4,
        dodge=0 if s['dodge']>=60 else 5 if w<7 else 12,
        speed=4 if s['speed']>=25 else 10 if w<7 else 19,
        piercing=195 if s['piercing']==0 else 68,pickup_range=1.2,
        harvesting=max(0,14-w),xp_gain=max(0,10-w),free_rerolls=10*max(0,17-w),
        items_price=-2*max(0,15-w),luck=1.5,number_of_enemies=-6)
    if guard:
        # Avoid paying repeatedly for attack speed above the effective frame
        # threshold. The upper three non-red SMG tiers share a 4-frame base.
        asp=s['attack_speed']
        val.update(ranged_damage=143 if w<=11 or s['ranged_damage']<18 else 95,
            armor=109 if s['armor']<min(19,w+2) else 47,
            speed=38 if s['speed']<min(37,2*w+7) else 10,
            max_hp=24 if s['max_hp']<29+3*w else 11,
            percent_damage=9 if w<=6 else 13,
            attack_speed=14 if asp<34 else 1)
    score=sum(val.get(k,0)*v for k,v in d.items())
    if guard:
        def frames(v,t):
            base=3 if t==3 else 4
            return 1+max(2,base*100//(100+v) if v>=0 else base*(100-v)//100)
        if d['attack_speed']:
            score+=sum(19*(frames(asp,t)-frames(asp+d['attack_speed'],t)) for _,t in b.weapons)
    # No positive score for regen or additional leech. Don't spend down innate sustain.
    score+=min(0,d['lifesteal'])*22
    bonus=dict(sharp_bullet=125,metal_plate=65,leather_vest=65,baby_with_a_beard=350,
        hedgehog=47,peaceful_bee=48 if w>6 else 0,adrenaline=120,
        metal_detector=100 if w<=13 else 30,gentle_alien=56 if w>=13 else 0,
        gummy_berserker=78 if w>=12 else 0,community_support=450,fin=65,
        ugly_tooth=70,tardigrade=120,vigilante_ring=13*max(0,18-w))
    score+=bonus.get(key.removeprefix('item_'),0)
    if score<=0 and m.phase!='upgrade':return -5000
    if not free and n<6 and w<=6:score-=85
    return score

def choose(m,ids,logits,guard=False):
    assert len(ids)==len(logits) and all(m.mask()[i] for i in ids)
    b=m.build;w=m.wave;n=len(b.weapons)
    def value(j):
        i=ids[j]
        if i==5:return 0
        if i==4:
            if m.phase=='upgrade':return 67 if m.paid<2 and b.cash-m.fee>=32 else -4900
            reserve=20+3*w if n<6 else 28+5*w
            if m.paid>=7 or (m.fee and b.cash-m.fee<reserve):return -4900
            return (115 if n<6 else 55 if any(t==0 for _,t in b.weapons) else 34)-m.fee
        c=m.cards[i]
        score=rate(m,c,guard)
        if m.phase=='shop':
            score-=m.cost(c)*(1 if w<7 else .70 if w<14 else .35 if w<19 else .08)
        elif m.phase=='item_found':score-=.35*c['base']
        return score+3*max(-5,min(5,float(logits[j])))
    return ids[max(range(len(ids)),key=value)]
