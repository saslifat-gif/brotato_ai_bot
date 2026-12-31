"""Sick with six Slingshots: rate + sustain, cautious early steering, no MPC."""
import sys,math,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'sickdex'))
import dex_trial as dx
from dex_trial import a,api,j,gear,guide,m,MED,SLING,OUT as BASELINE,STATE,SHA,sha,np,r,torch,ROOT,summary,record,mean,transfer
from arena_mtl import Network,arrays
from math import comb
DEV=ROOT/'runs/sling-dev-94810001'
RUN=ROOT/'runs/sling-mtl-94910001'
OUT=ROOT/'runs/sling-paired-95010001'
VALID=ROOT/'runs/sling-validation-95110001'
TRAIN,VAL,TEST=94910001,95110001,95210001
ARMS=('prior','shop','steer','both')

def quick(menu,ids,logits,order):
    if order:
        assert order.index in ids
        return order.index
    b=menu.build;s=b.effective();w=menu.wave
    full=len(b.weapons)==6
    def rank(i,z):
        if i==5:return 0
        if i==4:
            if menu.phase=='upgrade':return 88 if menu.paid<2 and b.cash-menu.fee>=24 else -1e5
            reserve=(15+3*w) if not full else (25+4*w)
            if menu.paid>=7 or menu.fee and b.cash-menu.fee<reserve:return -1e5
            return (158 if not full else 80 if w<10 else 46)-menu.fee
        c=menu.cards[i];d=c['delta'];k=c['id']
        if c['weapon']:return -1e6
        if k in guide.AVOID or d['piercing'] or d['bounce'] or d['lose_hp_per_second']>0:return -1e5
        if s['max_hp']+d['max_hp']<12:return -1e5
        # Prefer frequent attacks to realize the innate life steal, then
        # protect damage thresholds and speed once the opening stabilizes.
        v=dict(max_hp=23 if s['max_hp']<30+3*w else 9,
            lifesteal=122 if s['lifesteal']<32 else 47 if s['lifesteal']<40 else 6,
            attack_speed=51 if s['attack_speed']<min(55,7*w+6) else 23,
            ranged_damage=142 if s['ranged_damage']<w+4 else 90,
            speed=31 if s['speed']<min(26,3*w) else 9,armor=96 if s['armor']<w+1 else 48,
            percent_damage=10 if w<8 else 15,crit_chance=7,range=1.3,dodge=9 if s['dodge']<60 else 0,
            free_rerolls=8*max(0,16-w),items_price=-max(0,12-w),xp_gain=max(0,9-w),
            harvesting=max(0,10-w),luck=max(1,5-w*.3),pickup_range=.9,number_of_enemies=-7)
        val=sum(v.get(t,0)*x for t,x in d.items())
        if k==MED:val+=220 if not b.items[k] else 105
        if k=='item_tardigrade':val+=125
        if menu.phase=='shop':
            val-=menu.cost(c)*(1 if w<7 else .67 if w<14 else .32)
            if not full:val-=100
        if menu.phase=='item_found':val-=.35*c['base']
        if val<=0 and menu.phase!='upgrade':return -1e5
        return val+3*max(-5,min(5,float(z)))
    return max(zip(ids,logits),key=lambda arg:rank(*arg))[0]

def steer(self,games,w,obs,adj):
    # Reuse the exact Sick11 hazard guard before wave 11; no hidden targets.
    def params(g):
        if w>=11:return (1.8,2.2,8.,4.,1.,.65)
        if w==1 or g.arm2 not in ('both','steer'):return j.style(w)
        if w<=4:return (6.,1.6,2.4,2.1,1.,.60)
        return (4.,2.2,6.,3.,1.,.64)
    active=np.array([int(w>=11 or (w>=2 and g.arm2 in ('both','steer'))) for g in games],np.int32)
    cfg=np.asarray([params(g) for g in games],'d')
    self.stats=np.zeros((len(games),4),np.int32)
    def act(lane,i,n):
        api.steer11(lane.ptr,n,adj.ctypes.data+36*i,cfg.ctypes.data+48*i,obs.ctypes.data+4*i*j.native.WIDTH,active.ctypes.data+4*i)
    return act

def init():
    dx.init()
    baseline=r.read(BASELINE/'manifest.json')
    assert baseline['checkpoint']==SHA and baseline['dll']==sha(dx.lib.DLL)
    assert all(sha(dx.HERE/k)==v for k,v in baseline['pins'].items())
    # Bind before constructing lanes, in this process only. Keep the label
    # sampling wrapper around this steering function for on-policy training.
    j.Worker.start=dx.launch
    a.parent.Engine.guide=steer
    gear.TARGET['sick']={SLING:6}
    j.new=dx.opening
    m.ALL[MED]=m.convert(m.ITEMS[MED])
    for phase in ('shop','item_found'):
        if not any(c['id']==MED for c in m.POOL[phase,1]):m.POOL[phase,1].append(m.ALL[MED])
    torch.manual_seed(TRAIN)

class Engine(a.Engine):
    dex=True
    arms=None
    default='both'
    def wave(self,games,w,learn):
        if w==1:
            for i,g in enumerate(games):g.arm2=self.arms[i] if self.arms else self.default
        info=[dict(pct=g.battle.stats['percent_damage'],turrets=g.build.items.get(MED,0)) for g in games]
        steps=super().wave(games,w,learn)
        for lane,start,n in self.blocks:
            for i in range(n):
                z=np.empty(3,np.int32);api.dex_counts(lane.ptr,i,z.ctypes.data)
                v=games[start+i].log[-1];v.update(info[start+i])
                v.update(zip(('stone_hits','bounces','turret_hp'),map(int,z)))
                if self.dex:
                    assert 0<=z[1]<=z[0] and (v['turrets'] or not z[2])
                else:assert not z.any()
        return steps
    @torch.no_grad()
    def menus(self,games,learn):
        while True:
            todo=[g for g in games if g.phase not in ('done','combat')]
            if not todo:return
            x=np.zeros((len(todo),6,100),'f');mask=np.ones((len(todo),6),bool)
            choices=[];orders=[]
            for i,g in enumerate(todo):
                order=None if g.policy=='stock' else guide.offer_plan(g.menu)
                if order and order.merge>=0:guide.combine(g,order)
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
                rank=quick if g.arm2 in ('shop','both') else guide.choose
                choice=rank(menu,options,scores[:len(options)],order)
                assert choice in options and menu.mask()[choice]
                if choice<4 and menu.cards[choice]['kind']=='item':
                    k=menu.cards[choice]['id']
                    assert m.ITEMS[k]['unlocked'] and k not in guide.AVOID
                if learn and len(ids)>1 and choice in ids:
                    g.trades.append((torch.from_numpy(x[i].copy()),torch.from_numpy(mask[i].copy()),
                         ids.index(choice),menu.wave,torch.from_numpy(pred[i].copy())))
                assert g.step(choice)==0
                if order:
                    assert choice==order.index and tuple(sorted(t for k,t in g.build.weapons))==order.final
                    assert g.events[-1]['cost']==order.price and g.build.cash>=0
                g.menu_calls+=1
                assert g.menu_calls<2000




def audit(e,games,start):
    rows=[record(g) for g in games]
    assert e.count()-start==sum(g['ticks'] for g in rows) and not e.override
    for g in games:
        assert not g.build.items.get('item_whetstone')
        assert all(k==SLING for k,t in g.build.weapons)
        assert all(not w['redirect'] for w in g.log)
    return rows

def trial():
    init()
    DEV.mkdir(exist_ok=False)
    ids=list(range(94810001,94810033))
    r.save(DEV/'manifest.json',dict(parent=SHA,script=sha(Path(__file__)),seeds=ids,arms=ARMS,mpc=False,fallback=False,optimizer_updates=0))
    e=Engine(128);transfer(e.parts,r.weights(STATE));e.arms=[k for k in ARMS for _ in ids]
    try:
        start=e.count()
        games=e.play(ids*4,'DEVELOPMENT',False)
        audit(e,games,start)
        results={}
        for k in ARMS:
            rows=[record(g) for g in games if g.arm2==k]
            assert [x['seed'] for x in rows]==ids
            r.save(DEV/(k+'.json'),rows)
            q=results[k]=summary(rows)
            print(k,'W6 W9 W11 W17 wins mean wave',*[q[t] for t in ('w6','w9','w11','w17','wins','mean_wave')],flush=True)
        assert all(len({tuple(games[i+b*32].log[0]['tiers']) for b in range(4)})==1 for i in range(32))
        r.save(DEV/'summary.json',results)
    finally:e.close()
if __name__=='__main__':trial()
