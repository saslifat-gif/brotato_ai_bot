"""Train a masked neural shop policy by imitation on generated intermissions."""
from campaign import cards,reroll_fee,Loadout,Soldier
import random,math,torch,json,numpy as np
from torch import nn
from pathlib import Path

KEYS=list(cards)
NAMES=KEYS+['sling1','sling2','sling3','reroll','leave']
def model():
    net=nn.Sequential(nn.Linear(40,895),nn.ReLU(),nn.Linear(895,874),nn.ReLU(),
                      nn.Linear(874,202),nn.ReLU(),nn.Linear(202,17))
    assert sum(p.numel() for p in net.parameters())==1000000
    return net

def legal_weapon(b,t):
    return len(b.weapons)<6 or t in b.weapons or any(b.weapons.count(i)>=2 for i in (1,2,3))

observed_prices={}
price_changes=0
def shop_step(b,w,scale,roll,page,free,choose):
    # The 12 stat outputs, 3 weapon tiers, reroll, and leave are masked by legality only.
    fee=reroll_fee(w,roll)
    unit=round((18+4*w)*scale)
    prices=[0 if free else unit]*12+[round((15+3*w)*1.8**j*scale) for j in range(3)]+[fee,0]
    global price_changes
    if isinstance(b,Soldier):
        prices[12:15]=[round((base+3*w)*scale) for base in (20,39,74)]
    elif w in observed_prices and 12 in page and not free:
        assert scale==1
        prices[12]=observed_prices[w]
        price_changes+=1
    valid=[i for i in page if prices[i]<=b.cash and (i<12 or legal_weapon(b,i-11))]
    if not free:
        if roll<8 and b.cash>=fee:valid.append(15)
        valid.append(16)
    x=[b.stats[k]/(cards[k]*8) for k in KEYS]+[b.weapons.count(i)/6 for i in range(1,5)]
    x += [float(i in page) for i in range(15)]
    x += [w/20,b.cash/300,min(b.cash/unit,6)/6,scale,fee/50,roll/8,float(free),b.bank/200,b.level/20]
    assert len(x)==40
    action=choose(x,valid,b,w,prices,free,roll) if len(valid)>1 else valid[0]
    assert action in valid
    b.cash-=prices[action]
    if action<12:
        k=KEYS[action];b.stats[k]+=cards[k]
    elif action<15:
        if not b.promote(action-11):raise RuntimeError('illegal merge')
    assert b.cash>=0 and len(b.weapons)<=6
    return action

def visit(b,w,s,scale,levels,crates,choose):
    rng=random.Random(s*100+w)
    history=[]
    for _ in range(crates):
        k=rng.choice(KEYS);b.stats[k]+=cards[k];history.append('crate_'+k)
    for _ in range(levels):
        a=shop_step(b,w,scale,0,rng.sample(range(12),4),True,choose)
        history.append('free_'+NAMES[a])
    for roll in range(9):
        weapon=rng.random() < (.65 if w<=3 else .35)
        tier=1+int(rng.random()<min(.55,.03*w))+int(rng.random()<max(0,(w-10)*.02))
        page=rng.sample(range(12),4-int(weapon))
        if weapon:page.append(11+tier)
        while True:
            a=shop_step(b,w,scale,roll,page,False,choose)
            history.append(('shotgun'+str(a-11)) if isinstance(b,Soldier) and 12<=a<15 else NAMES[a])
            if a==16:return history
            if a==15:break
            page.remove(a)
    raise RuntimeError('shop did not exit')

def teacher(b,w,prices,free,roll):
    # Surrogate for relative durability, damage, recovery and future spending power.
    # Only used to create imitation labels, never called by the neural policy.
    h,armor,dodge,speed,regen,steal,pct,atk,rd,reach,crit,harv=(b.stats[k] for k in KEYS)
    n=len(b.weapons);unit=round(18+4*w)
    need=max(0,1-h/(3*(w+6)))
    hp=100*math.log1p(3/h)*(1+.45*need)
    weapon_avg=sum((0,10,13,16,20)[k] for k in b.weapons)/n
    value=[
        hp,100*math.log1p(1/(15+armor)),300/max(40,100-dodge) if dodge<60 else 0,
        7/(1+speed/15),6/(1+regen/6),7*n/6/(1+steal/4),
        425/(140+pct),450/(140+atk),145/(weapon_avg+.8*rd),
        3.6/(1+reach/60),245/(103+crit),
        (19-w)*(6.6 if harv==0 else 5)*6/(47+2*w)
    ]
    for t in [1,2,3]:
        value.append((80/n+hp+2*t) if n<6 else (4+1.8*t))
    if free:return value+[0.,0.]
    # Charge for foregone alternative offers. Favor completing six slots early.
    unit=prices[0]
    budget=b.cash/unit
    threshold=(4.9 if w<17 else 3.6 if w<19 else .25)
    if n<6 and roll<3:threshold+=8
    if budget>2.5:threshold*=.69
    value=[v-threshold*p/unit for v,p in zip(value,prices[:15])]
    # Leave a little cash if a reroll cannot produce an affordable card.
    spare=b.cash-prices[15]
    reroll=-3
    if spare>=min(prices[12],unit):
        reroll=(6 if n<6 else 1.7)-2.5*prices[15]/unit-.35*roll
        if w==19:reroll=max(.12,reroll)
    return value+[reroll,0.]

def examples(first,n):
    X=[];Y=[];M=[]
    for s in range(first,first+n):
        rng=random.Random(s);b=Loadout();scale=rng.choice([1.,1.,1.,1.25,1.5])
        explore=rng.random()*.45
        def collect(x,valid,b,w,prices,free,roll):
            values=teacher(b,w,prices,free,roll)
            target=max(sorted(valid),key=values.__getitem__)
            X.append(x);Y.append(target);M.append([i in valid for i in range(17)])
            return rng.choice(valid) if rng.random()<explore else target
        for w in range(1,20):
            # Synthetic income varies independently of the evaluation campaigns.
            b.cash+=int(rng.uniform(.35,1.5)*min(225,4+w*w*2.2))
            b.harvest();b.bank=rng.randrange(0,10*w)
            gains=int(rng.random()<(.23 if w==1 else .85))
            b.level+=gains;b.stats['max_hp']+=gains
            visit(b,w,s,scale,gains,int(rng.random()<.14),collect)
    return torch.tensor(X,dtype=torch.float32),torch.tensor(Y),torch.tensor(M,dtype=torch.bool)

def fit():
    torch.manual_seed(71)
    net=model()
    x,y,m=examples(20000,768);vx,vy,vm=examples(30000,96)
    print('examples',len(x),len(vx),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.0001)
    for epoch in range(12):
        net.train()
        for i in torch.randperm(len(x)).split(512):
            logits=net(x[i]).masked_fill(~m[i],-1e9)
            loss=nn.functional.cross_entropy(logits,y[i])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        net.eval();schedule.step()
        with torch.no_grad():
            p=torch.cat([net(a) for a in vx.split(512)]).masked_fill(~vm,-1e9)
            acc=(p.argmax(1)==vy).float().mean().item()
            print('epoch',epoch+1,'validation accuracy',round(acc,5),flush=True)
    torch.save(net.state_dict(),'shop1M.pt')
    Path('fit.json').write_text(json.dumps(dict(parameters=1000000,examples=len(x),validation=len(vx),accuracy=acc)))

def policy():
    net=model()
    net.load_state_dict(torch.load('shop1M.pt',map_location='cpu',weights_only=True))
    net.eval()
    @torch.inference_mode()
    def choose(x,valid,*args):
        scores=net(torch.tensor(x,dtype=torch.float32)).tolist()
        return max(sorted(valid),key=scores.__getitem__)
    return choose
if __name__=='__main__':fit()
