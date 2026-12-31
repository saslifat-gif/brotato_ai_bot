"""Sick six-SMG W11 + aggressive collector + funded tier upgrades."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
import upgrade
sys.path.insert(0,str(HERE.parent/'sickrush'))
import compare as rush
import joint10 as j
from joint10 import *
TRAIN,VAL,TEST,SMOKE=93210001,93310001,93410001,93510001
RUN=ROOT/'runs/sick-merge10-93210001'
VALID=ROOT/'runs/sick-merge-validation-93310001'
def pins():
    paths=[HERE/k for k in ('train.py','upgrade.py','validation.py','charts.py')]
    paths+=[rush.D/'compare.py',rush.D/'compile_rush.py',rush.D/'rush.cpp',rush.DLL,rush.STATE,rush.K/'checkpoint.json',
            ROOT.parent/'trial-marathon/match-048/sick_rush.json']
    return {**j.pins(),**{str(p.resolve().relative_to(ROOT.parent)):sha(p) for p in paths}}
def init():
    rush.init()
    parent=r.read(ROOT.parent/'trial-marathon/match-048/sick_rush.json')
    assert parent['checkpoint']==rush.SHA and not parent['mpc_calls'] and not parent['fallback']
    assert r.read(ROOT/'runs/sick-rush-paired-93010001/manifest.json')['dll']==sha(rush.DLL)
    assert max(rush.SEEDS)<93110001<TRAIN and TRAIN+50000<VAL and VAL+256<TEST and TEST+1000<SMOKE
    torch.manual_seed(TRAIN)

def learning():
    net=j.learning()
    transfer(net[2],r.weights(rush.STATE))
    return net

class Engine(j.Engine):
    guide=rush.Engine.guide
    policies=None
    def __init__(self,n,workers=4):
        super().__init__(n,workers)
        transfer(self.parts,r.weights(rush.STATE))
    def wave(self,games,w,learn):
        if w==1:
            assert not self.policies or len(games)==len(self.policies)
            for i,g in enumerate(games):
                g.variant='rush'
                g.policy=self.policies[i] if self.policies else 'merge'
                assert g.arm=='both' and g.policy in ('stock','merge')
        steps=super().wave(games,w,learn)
        for lane,a,k in self.blocks:
            for i in range(k):
                z=np.empty(3,np.int32)
                rush.api.earnings(lane.ptr,i,z.ctypes.data)
                v=games[a+i].log[-1]
                assert 0<=z[1]<=z[0]
                if v['status']!=1:assert v['bank']>=z[0]-z[1]
                v.update(zip(('generated','collected','pickups'),map(int,z)))
                v.update(zip(('targets','crowded','redirect','exposed'),map(int,self.stats[a+i])))
        return steps
    @torch.no_grad()
    def menus(self,games,learn):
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
                choice=upgrade.decide(menu,options,scores[:len(options)],order,g.policy,rules)
                assert choice in options and menu.mask()[choice]
                if choice<4 and menu.cards[choice]['kind']=='item':
                    k=menu.cards[choice]['id']
                    assert m.ITEMS[k]['unlocked'] and k not in rules.AVOID
                if learn and len(ids)>1 and choice in ids:
                    g.trades.append((torch.from_numpy(x[i].copy()),torch.from_numpy(mask[i].copy()),
                         ids.index(choice),menu.wave,torch.from_numpy(pred[i].copy())))
                assert g.step(choice)==0
                if order:
                    assert choice==order.index and tuple(sorted(t for k,t in g.build.weapons))==order.final
                    assert g.events[-1]['cost']==order.price and g.build.cash>=0
                g.menu_calls+=1
                assert g.menu_calls<2000

def metrics(rows):
    return dict(j.metrics(rows),**upgrade.stats(rows))
def check():
    init()
    e=Engine(12)
    try:
        games=e.play(range(SMOKE,SMOKE+12),'CHECK',True,until=3)
        move,trade=arrays(games)
        movement,shop,parts=learning()
        loss,_,err=losses(movement,shop,move,trade)
        loss.backward();grad=gradients(parts)
        assert err.item()<.003 and all(math.isfinite(v) and v>0 for v in grad.values()),(err,grad)
        print('No optimizer | replay',err.item(),'gradients',grad,len(move[0]),len(trade[0]),'MPC 0')
    finally:e.close()

def train():
    RUN.mkdir(exist_ok=False)
    print('SICK + SMG | pair + replace, aggressive | D5 | 10M additional combat decisions | training only | no MPC / fallback')
    init()
    model=learning();parts=model[2];initial=state(parts)
    opt=torch.optim.AdamW([dict(params=list(net.parameters()),lr=RATES[k]) for k,net in parts.items()],weight_decay=.002)
    e=Engine(128);transfer(e.parts,initial)
    meta=dict(pins=pins(),parent=rush.SHA,parent_steps=10_160_731,collector='rush',manual_merging=True,params=r.read(BASE)['params'],goal=GOAL,seed=TRAIN,validation=VAL,test=TEST,
        optimizer='fresh AdamW',method='outcome-weighted movement and legal guide shopping imitation + KL',
        rates=RATES,epochs=EPOCHS,mpc=False,fallback=False,build=rules.URL)
    r.save(RUN/'manifest.json',meta)
    print('Verified Sick models:',meta['parent'],'|',torch.cuda.get_device_name(0))
    start=time.monotonic()
    steps=updates=count=wins=shop_calls=mov=trades=0;history=[]
    try:
        while steps<GOAL:
            if (RUN/'STOP').exists():print('STOP at completed batch boundary');return
            k=len(history)+1
            n=32 if not steps else min(128,max(12,math.ceil((GOAL-steps)*count/steps)))
            ids=list(range(TRAIN+count,TRAIN+count+n))
            assert ids[-1]<TRAIN+50000
            print(f'Batch {k:02} | {steps:,}/{GOAL:,} training steps | {wins}/{count} training clears',flush=True)
            games=e.play(ids,f'TRAIN {k:02}',True,steps)
            rows=list(map(record,games));stats=metrics(rows)
            dest=RUN/f'batch-{k:02}';dest.mkdir()
            r.save(dest/'episodes.json',rows)
            learn=optimize(model,opt,games)
            steps+=stats['policy_calls'];wins+=stats['wins'];count+=n;shop_calls+=stats['shop_calls']
            updates+=learn['updates'];mov+=learn['moves'];trades+=learn['shops']
            data=state(parts)
            delta={k:math.sqrt(sum(float((data[k][name]-initial[k][name]).square().sum()) for name,_ in net.named_parameters())) for k,net in parts.items()}
            assert all(math.isfinite(v) and v>0 for v in delta.values())
            torch.save(data,dest/'joint.pt')
            torch.save(dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),dest/'optimizer.pt')
            loaded=r.weights(dest/'joint.pt')
            assert all(torch.equal(t,loaded[k][key]) for k,net in data.items() for key,t in net.items())
            transfer(e.parts,loaded)
            info=dict(batch=k,checkpoint=dest.name,steps=steps,campaigns=count,wins=wins,updates=updates,shop_calls=shop_calls,
                samples=mov,shop_samples=trades,train=learn,seeds=ids,metrics=stats,delta=delta,goal=GOAL,
                hash=sha(dest/'joint.pt'),optimizer_hash=sha(dest/'optimizer.pt'),elapsed=time.monotonic()-start,
                mpc=False,fallback=False,max_delta=float(e.max_delta))
            r.save(dest/'checkpoint.json',info)
            history.append(info)
            r.save(RUN/'progress.json',dict(phase='done' if steps>=GOAL else 'training',**info))
            print(f"CHECKPOINT {k:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | batch wins {stats['wins']}/{n} | W6 {stats['w6']}/{n} W9 {stats['w9']}/{n} W11 {stats['w11']}/{n} W17 {stats['w17']}/{n} | wave {stats['mean_wave']:.2f} | damage {stats['mean_damage']:.1f} | income {stats['mean_income']:.1f}")
            print("Manual merges",stats['manual_merges'],"| six blue+ W8",stats['six_tier2_w8'],"/",stats['entered_8'],"| six purple+ W14",stats['six_tier3_w14'],"/",stats['entered_14'])
            print('Verified changes',delta,'|',updates,'updates |',round(steps/info['elapsed']),'steps/s | SHA256',info['hash'],flush=True)
    finally:e.close()
    assert [s for q in history for s in q['seeds']]==list(range(TRAIN,TRAIN+count))
    assert steps==sum(q['metrics']['policy_calls'] for q in history) and pins()==meta['pins']
    r.save(RUN/'training.json',history)
    print(f'Training complete | {steps:,} decisions | {wins}/{count} training wins | {updates} updates | {shop_calls} shop calls | independent validation next, no deployment.')
if __name__=='__main__':
    if sys.argv[1:]==['--check']:check()
    elif sys.argv[1:]==['--train']:train()
    else:raise SystemExit('Use --check or --train')
