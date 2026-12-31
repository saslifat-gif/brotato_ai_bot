import numpy as np
def can_buy(guns,slots,tier,delta):
    """The bridge can mark a weapon affordable even when it cannot fit."""
    if tier:
        return len(guns)<slots or (len(guns)==slots and tier<4 and tier in guns)
    return delta.get("lose_hp_per_second",0)<=0

def urgency(w,cash):
    # A normal wallet retains the old price discipline. Spend surplus sooner
    # as the remaining number of shops falls. Shop 19 is the final shop.
    if w<12:return 0.
    if w>=19:return 1.
    reserve=60+18*(18-w)
    return min(1.,max(0.,(cash-reserve)/480.))*min(1.,(w-10)/4.)

def rank(menu,ids,logits,profile,trace=None):
    w=menu.wave;b=menu.build;s=b.effective();cash=b.cash
    n=len(b.weapons);free=menu.phase!='shop';up=menu.phase=='upgrade'
    if profile=='original':return ids[int(logits.argmax())]
    defense,leech,econ,sp,off,mix,rr=PROFILES[profile]
    life=s['lifesteal'];speed=s['speed']
    armor=s['armor'];hp=s['max_hp'];dodge=s['dodge']
    at=s['attack_speed'];rd=s['ranged_damage']
    eco=max(0,14-w)*econ
    val=dict(harvesting=eco*1.18,xp_gain=eco*.29,items_price=-eco*1.6,free_rerolls=eco*14,
       max_hp=defense*(14 if hp<40 else 9 if hp<65 else 6),
       armor=defense*(43 if armor<12 else 32 if armor<24 else 21),
       lifesteal=leech*(55 if life<6 else 30 if life<12 else 15 if life<20 else 6),
       dodge=defense*(6 if dodge<40 else 3 if dodge<60 else .2),
       hp_regeneration=defense*(9 if life<8 else 5),
       ranged_damage=off*(51 if rd<8 else 32 if rd<15 else 19),
       percent_damage=off*(5.5 if s['percent_damage']<30 else 3.6),
       attack_speed=off*(8 if at<34 else 4 if at<51 else 1),
       crit_chance=off*2,range=off*(.9 if s['range']<75 else .3),
       speed=sp*(16 if speed<17 else 10 if speed<30 else 3 if speed<46 else 1),
       luck=1,pickup_range=1.4,number_of_enemies=-13,hp_start_next_wave=20)
    if profile in ('runner','drain','tempo2','speed'):
        val['speed']=sp*(18 if speed<26 else 12 if speed<42 else 7 if speed<60 else 3)
        val['armor']=defense*(54 if armor<10 else 38 if armor<18 else 22)
        val['lifesteal']=leech*(56 if life<7 else 34 if life<14 else 19 if life<22 else 6)
        val['max_hp']=defense*(19 if hp<38 else 12 if hp<65 else 7)
        val['harvesting']=max(0,14-w)*econ*1.4
        val['number_of_enemies']=-21
        val['attack_speed']=off*(12 if at<1 else 9 if at<34 else 2)
        val['ranged_damage']=off*(64 if rd<6 else 38 if rd<13 else 19)
        val['items_price']=-eco*2.3
        val['xp_gain']=eco*.44
    focused=profile in ('burst','burst2','rush','burst3','burst4','burst5')
    if focused:
        val.update(
            harvesting=eco*1.4,xp_gain=eco*.46,items_price=-eco*2.4,number_of_enemies=-25,
            speed=sp*(19 if speed<20 else 12 if speed<36 else 6 if speed<48 else 2.5),
            max_hp=defense*(18 if hp<39 else 12 if hp<60 else 7),
            armor=defense*(51 if armor<8 else 38 if armor<15 else 23),
            ranged_damage=off*(75 if rd<5 else 57 if rd<11 else 34 if rd<16 else 16),
            lifesteal=leech*(57 if life<6 else 39 if life<11 else 14 if life<16 else 5),
            attack_speed=off*(15 if at<1 else 12.2 if at<34 else 1 if at<40 else .2),
            percent_damage=off*(6 if s['percent_damage']<25 else 4),range=.55)
    scores=[];fee=menu.fee
    spend=0. if free else urgency(w,cash)
    if spend:
        val['max_hp']*=1+spend*(.55 if hp<80 else .15)
        val['armor']*=1+spend*(.42 if armor<16 else .15)
        val['dodge']*=1+.7*spend
        val['hp_regeneration']*=1+.4*spend
        val['enemy_health']=-4
        val['damage_against_bosses']=2
    price_factor=(1.12 if w<8 else .85 if w<12 else .66 if w<18 else .24)*(1-.86*spend)
    for j,i in enumerate(ids):
        if i==5:score=0
        elif i==4:
            if up:
                score=(65 if w<=4 else 88 if w<=9 else 110)-fee*2.2
                if menu.paid>=4 or (n<6 and cash<fee+25):score=-1000
            else:
                reserve=22 if n<6 else (29+w if w<9 else 18+2*w)
                score=(16 if w<5 else 26 if w<10 else 38)-fee
                if spend:
                    # Search a few more pages only when at least one more
                    # normal purchase is affordable after the fee.
                    reserve=max(reserve,90 if w<19 else 55)
                    score+=spend*46
                if (fee>0 and cash-fee<reserve) or (fee>0 and menu.paid>=7):score=-1000
            score*=rr
        else:
            c=menu.cards[i];price=menu.cost(c)
            if c['weapon']:
                score=(400+100*c['tier'] if n<6 else off*(54+33*c['tier']+(22 if c['tier']==2 else 0)))
            else:
                score=sum(val.get(k,0)*v for k,v in c['delta'].items())
                if focused:
                    delta=c['delta']['attack_speed']
                    for cutoff in (1,34):
                        if at<cutoff<=at+delta:score+=75*off
                        if at+delta<cutoff<=at:score-=120*off
                    if c['delta']['ranged_damage']>0 and rd<5 and w<9:score+=38
                    if c['delta']['harvesting']>0 and w<=6:score+=28
                if not free and n<6 and w<=4:score-=40 if c['delta']['harvesting']>0 else 90
            if not free:
                # Never turn an unknown or net harmful card into a purchase
                # purely because skipping also has a negative network logit.
                if (spend and score<=0) or c['delta'].get('lose_hp_per_second',0)>0:
                    score=-1000
                else:
                    score-=price*price_factor
            elif not up:score-=c['base']*.38
        scores.append(score+mix*float(logits[j]))
    if trace is not None:
        trace.update(scores=scores,urgency=spend,price_factor=price_factor if not free else 0,
                     fee=fee,cash=cash,ids=ids)
    return ids[int(np.argmax(scores))]
PROFILES={'burst':(1.21,1.55,1.48,2.15,1.37,1.25,1.6)}

class RollLedger:
    """Track shop rerolls separately from upgrades and unconfirmed UI clicks."""
    def __init__(self):
        self.wave=None

    def observe(self,state,requests,saved):
        wave=state['wave']['number']
        cash=state['counters']['materials']
        build=state['build']
        items=build.get('items') or ()
        grant=sum(int(e['value']) for item in items for e in item.get('effects',())
                  if e.get('key')=='free_rerolls' and isinstance(e.get('value'),(int,float)))
        inventory=tuple(sorted(i['id'] for i in [*items,*build['weapons']]))
        page=tuple(sorted((a['id'],(a.get('choice') or {}).get('id',''))
                          for a in state['ui']['actions'] if a.get('name')=='BuyButton'))
        saved=saved or {}
        valid=(saved.get('wave',wave)==wave and saved.get('cash',cash)==cash
               and all(type(saved.get(k)) is int and saved[k]>=0 for k in ('free','paid')))
        if self.wave!=wave or requests<self.requests:
            self.pending=False
            self.wave=wave
            self.paid=max(0,requests-grant)
            self.free=max(0,grant-requests)
            source='inventory'
            if valid:
                self.paid,self.free=saved['paid'],saved['free']
                source='snapshot'
        else:
            source='unchanged'
            self.pending=self.pending or requests>self.requests
            if inventory!=self.inventory:
                self.free=max(0,self.free+grant-self.grant)
                self.pending=False
                source='inventory change'
            elif self.pending and (page!=self.page or cash<self.cash):
                self.pending=False
                if cash<self.cash:
                    self.paid+=1
                    self.free=0
                    source='paid roll'
                else:
                    self.free=max(0,self.free-1)
                    source='free roll'
            # A free roll does not change cash. The save can lag one or
            # more pages, so never restore a consumed roll from that save.
            if valid and saved['paid']==self.paid and saved['free']<=self.free:
                self.free=saved['free']
                source='snapshot'
        self.requests,self.cash,self.page=requests,cash,page
        self.inventory,self.grant=inventory,grant
        return self.paid,self.free,source
