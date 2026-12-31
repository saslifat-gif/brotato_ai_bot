"""Independent frozen D5 comparisons, no training or native control."""
from pathlib import Path
import sys,math
import profiles
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'sickmerge'))
import train as p
from train import r,m,j,ROOT,sha,np,torch,upgrade,rules,transfer,record,metrics,mean
SHA='9e8baa59b234ef0d781faa4a8ac2db414377852f77a1b5e39aba5da6162022fb'
STATE=p.RUN/'batch-05/joint.pt'
flags0=m.flags
KB=m.BUFFS.index('knockback')
def flags(battle):
    x=flags0(battle)
    b=battle.build
    assert b.weapons and len({w for w,t in b.weapons})==1
    orig=x[KB]
    w,t=b.weapons[0]
    if b.mode!='legacy':x[KB]=profiles.bound(w,t,orig)
    battle.force=(int(orig),int(x[KB]))
    return x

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

class Engine(p.Engine):
    def guide(self,games,w,obs,adj):
        active=np.full(len(games),int(w>=11),np.int32)
        def params(g):
            if w<11:return j.style(w)
            if g.mode in ('route','both') and w!=20:return (1.1,3.4,15.,5.,1.,.72)
            return (1.8,2.2,8.,4.,1.,.65)
        cfg=np.array([params(g) for g in games],'d')
        mode=np.array([0 if w==20 or (g.mode in ('route','both') and w>=11) else 1 for g in games],np.int32)
        self.stats=np.zeros((len(games),4),np.int32)
        def move(lane,a,k):
            p.rush.api.rush(lane.ptr,k,adj.ctypes.data+36*a,cfg.ctypes.data+48*a,obs.ctypes.data+4*a*j.native.WIDTH,
                active.ctypes.data+4*a,mode.ctypes.data+4*a,self.stats.ctypes.data+16*a)
        return move
    def wave(self,games,w,learn):
        assert not learn
        if w==1:
            for g,t in zip(games,self.variants):g.mode=g.build.mode=t
        battles=[g.battle for g in games]
        steps=super().wave(games,w,False)
        for g,b in zip(games,battles):
            v=g.log[-1]
            v.update(kb=b.force[0],applied_kb=b.force[1],pct=b.stats['percent_damage'])
            assert g.mode=='legacy' or v['applied_kb']>=0
        return steps
    @torch.no_grad()
    def menus(self,games,learn):
        assert not learn
        while True:
            todo=[g for g in games if g.phase not in ('done','combat')]
            if not todo:return
            x=np.zeros((len(todo),6,100),'f');mask=np.ones((len(todo),6),bool)
            choices=[];orders=[]
            for i,g in enumerate(todo):
                order=None if g.policy=='stock' else upgrade.offer_plan(g.menu)
                if order and order.merge>=0:upgrade.combine(g,order)
                orders.append(order)
                ids,features=m.old_offers(g.menu)
                choices.append(ids);x[i,:len(ids)]=features;mask[i,:len(ids)]=False
            pred=self.shop(torch.from_numpy(x).cuda(),torch.from_numpy(mask).cuda()).cpu().numpy()
            assert np.isfinite(pred).all()
            self.menu_calls+=len(todo)
            for i,g in enumerate(todo):
                menu=g.menu;ids=choices[i]
                options=ids;scores=pred[i].copy()
                # The legacy upgrade reroll is an external legal rule, not a masked network label.
                if menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
                    options=ids+[4];scores[len(ids)]=0
                order=orders[i]
                fn=power_buy if g.mode in ('build','both') else upgrade.decide
                choice=fn(menu,options,scores[:len(options)],order,g.policy,rules)
                assert choice in options and menu.mask()[choice]
                if choice<4 and menu.cards[choice]['kind']=='item':
                    k=menu.cards[choice]['id']
                    assert m.ITEMS[k]['unlocked'] and k not in rules.AVOID
                assert g.step(choice)==0
                if order:
                    assert choice==order.index and tuple(sorted(t for k,t in g.build.weapons))==order.final
                    assert g.events[-1]['cost']==order.price and g.build.cash>=0
                g.menu_calls+=1
                assert g.menu_calls<2000


def main():
    p.init()
    assert r.read(p.RUN/'manifest.json')['pins']==p.pins()
    assert sha(STATE)==SHA==r.read(p.VALID/'selected.json')['selected']['hash']
    m.flags=flags
    arms=('legacy','corrected','route','both')
    ids=list(range(95410001,95410033))
    out=ROOT/'runs/sick-force-95410001'
    out.mkdir(exist_ok=False)
    r.save(out/'manifest.json',dict(parent=SHA,seeds=ids,arms=arms,source=sha(Path(__file__)),profiles=profiles.limits,
        bound=sha(D/'profiles.py'),mpc=False,fallback=False,optimizer_updates=0))
    e=Engine(128);transfer(e.parts,r.weights(STATE))
    e.variants=[k for k in arms for _ in ids]
    results={};data={}
    try:
        before=e.count()
        games=e.play(ids*len(arms),'FORCE',False)
        assert e.count()-before==sum(sum(w['ticks'] for w in g.log) for g in games)
        for k in arms:
            rows=[record(g) for g in games if g.mode==k]
            assert [x['seed'] for x in rows]==ids
            r.save(out/(k+'.json'),rows)
            q=results[k]=metrics(rows);data[k]=rows
            print(k,'W6 W9 W11 W17 wins mean wave',*[q[t] for t in ('w6','w9','w11','w17','wins','mean_wave')],flush=True)
        for l,c,k in zip(data['legacy'],data['corrected'],data['route']):
            assert c['waves'][:10]==k['waves'][:10]
            for x,y in zip(l['waves'],c['waves']):
                if x['kb']<0:break
                assert x==y
        r.save(out/'summary.json',results)
    finally:e.close()
if __name__=='__main__':main()
