def power_buy(menu,ids,scores,order,mode,policy):
    b=menu.build;s=b.effective();w=menu.wave
    if order and len(b.weapons)<6:return order.index
    def rank(i,z):
        if i==5:return 0.
        if i==4:
            if menu.phase=='upgrade':return 98 if menu.paid<2 and b.cash-menu.fee>=28 else -1e5
            if menu.paid>=7 or menu.fee and b.cash-menu.fee<20+4*w:return -1e5
            return (130 if len(b.weapons)<6 else 78)-menu.fee
        c=menu.cards[i];d=c['delta'];key=c['id']
        if c['weapon']:return -1e5
        if key in policy.AVOID or d['lose_hp_per_second']>0 or s['max_hp']+d['max_hp']<12:return -1e5
        base=s['attack_speed']
        val=dict(ranged_damage=187 if s['ranged_damage']<2*w+1 else 125,
            percent_damage=19 if s['percent_damage']<4*w else 12,attack_speed=15 if base<34 else 2,
            crit_chance=7,range=.8,armor=116 if s['armor']<w+1 else 52,
            max_hp=18 if s['max_hp']<26+3*w else 8,dodge=9 if w<10 else 16,
            speed=34 if s['speed']<min(47,3*w+2) else 6,
            piercing=130 if s['piercing']==0 else 26,luck=1.5,harvesting=max(0,12-w),
            xp_gain=max(0,12-w),free_rerolls=9*max(0,18-w),consumable_heal=9,
            items_price=-2*max(0,14-w),number_of_enemies=-10,enemy_speed=-14,enemy_health=-6)
        score=sum(val.get(k,0)*v for k,v in d.items())
        if base<34<=base+d['attack_speed']:score+=104
        if base>=34>base+d['attack_speed']:score-=104
        score+=min(0,d['lifesteal'])*22
        score+=dict(item_baby_with_a_beard=350,item_sharp_bullet=128,item_tardigrade=180,
             item_ugly_tooth=145,item_vigilante_ring=32*max(0,18-w),
             item_adrenaline=120,item_metal_detector=83 if w<13 else 0).get(key,0)
        if menu.phase=='shop':
            score-=menu.cost(c)*(1.05 if w<7 else .68 if w<14 else .35)
            if len(b.weapons)<6:score-=90
        elif menu.phase=='item_found':score-=.35*c['base']
        if score<=0 and menu.phase!='upgrade':return -1e5
        return score+3*max(-5,min(5,float(z)))
    if order:return order.index
    return max(zip(ids,scores),key=lambda v:rank(*v))[0]
