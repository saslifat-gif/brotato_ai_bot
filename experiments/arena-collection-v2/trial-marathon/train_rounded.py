"""Offline imitation of the local six-SMG heuristic on augmented native shops."""
from v4.rounded_shop import *
import random,math
torch.set_num_threads(3)
torch.manual_seed(107)
def dataset(ids,seed,reps):
    rng=random.Random(seed)
    rows=[]
    for i in ids:
        for line in Path('match-%03d/shop.jsonl'%i).read_bytes().splitlines():
            r=json.loads(line)
            if r['phase'] not in ('shop','upgrade'):continue
            free=r['phase']=='upgrade'
            w=r['wave']['number']
            for _ in range(reps):
                n=min(6,rng.randint(1,3)+rng.randint(w//2,w*2))
                guns=tuple(rng.randint(1,min(4,1+w//5)) for _ in range(n))
                stats=Counter({k.removeprefix('stat_'):v for k,v in r['build']['stats'].items()})
                stats.update(speed=rng.randint(0,6),armor=rng.randint(0,w//3),ranged_damage=rng.randint(0,w),lifesteal=rng.randint(0,w//2),piercing=rng.choice([0,0,1]))
                hp=max(15,stats['max_hp']+rng.randint(-w,w))
                stats['max_hp']=hp
                b=Build(w,guns,stats,Counter(),hp)
                cash=int(max(2,r['counters']['materials']*rng.uniform(.6,2.4)))
                roll=0 if free else rng.randint(0,6)
                fee=reroll_fee(w,roll)
                acts=[];scores=[]
                for a in r['actions']:
                    if a['role']!=('upgrade_choice' if free else 'buy') or not a.get('choice'):continue
                    c=a['choice']
                    if not free:
                        if a.get('name')!='BuyButton':continue
                        if c['id'].startswith('weapon_'):
                            if rng.random()<.30:continue
                            t=rng.choice(guns) if n==6 and rng.random()<.75 else rng.randint(1,min(4,1+w//5))
                            c=dict(id='weapon_smg_'+str(t),price=max(1,int(c['price']*rng.uniform(.8,1.2))),effects=[])
                        if not 0<=c.get('price',-1)<=cash or b.score(c)<=0:continue
                    acts.append(dict(role=a['role'],choice=c))
                    scores.append(b.score(c) if free else b.buy_priority(c,cash))
                if not free:
                    if fee<=cash and roll<8:
                        acts.append(dict(role='reroll'))
                        scores.append(4 if (w==19 or cash-fee>=(12+3*w)*(1 if n<6 else 1.6)) else -4)
                    acts.append(dict(role='next_wave'));scores.append(1.0)
                if len(acts)<2 or len(acts)>6:continue
                rows.append((encode(b,cash,roll,fee,free,acts),scores,any(smg_tier((a.get('choice') or {}).get('id','')) for a in acts)))
    x=torch.zeros(len(rows),6,70);y=torch.full((len(rows),6),-1e6);smg=[]
    for i,(xx,yy,has) in enumerate(rows):
        x[i,:len(xx)]=torch.tensor(xx)
        y[i,:len(xx)]=torch.tensor(yy).clamp(-20,50)
        smg.append(has)
    return x,y,torch.tensor(smg)
train=dataset([1,2,3,4,6,7,8,9,10,11,12],51,12)
test=dataset([5,13,14],2107,4)
net=ShopTransformer()
opt=torch.optim.AdamW(net.parameters(),lr=.0015)
x,y,_=train
print('training',len(x),'holdout',len(test[0]),flush=True)
for e in range(9):
    net.train()
    for ix in torch.randperm(len(x)).split(192):
        target=y[ix]
        pred=net(x[ix],target<-1000)
        loss=nn.functional.cross_entropy(pred,(target/2.5).softmax(-1))
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
    print(e,float(loss),flush=True)
net.eval()
with torch.no_grad():
    x,y,smg=test
    pred=net(x,y<-1000)
    ok=y.gather(1,pred.argmax(1,keepdim=True)).flatten()==y.max(1).values
    report=dict(teacher='smg_survival.Build plus reroll budget',train=len(train[0]),held_out_matches=[5,13,14],held_out_augmented=len(x),correct=int(ok.sum()),smg_pages=int(smg.sum()),smg_correct=int(ok[smg].sum()),params=sum(p.numel() for p in net.parameters()))
    print(report)
    assert torch.isfinite(pred).all() and ok.float().mean()>.7 and ok[smg].float().mean()>.7
    assert not MODEL.exists()
    torch.save(net.state_dict(),MODEL)
    report['sha256']=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    MODEL.with_suffix('.json').write_text(json.dumps(report,indent=2))
