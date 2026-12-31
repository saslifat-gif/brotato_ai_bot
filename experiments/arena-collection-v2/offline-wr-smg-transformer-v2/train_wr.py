"""Distill SMG preferences on earlier recorded offers and randomized arena menus."""
from wr_policy import *
import sys,os,time,random,numpy as np
from torch.nn import functional as F
TRIAL=Path(os.environ.get('WR_TRIAL',str(D.parent/'trial-marathon')))
torch.set_num_threads(1)
def teacher(view):
    b,cash,roll,fee,free,acts=view
    def score(a):
        role=a['role']
        if role=='next_wave':return .15
        if role=='reroll':
            reserve=13+3*b.wave if b.wave<19 else 22
            return (6.2 if len(b.guns)<6 else 2.4)-roll*.33 if (not fee or cash-fee>=reserve) else -1.
        c=a['choice']
        if free:return b.score(c)
        return b.buy_priority(c,cash)
    return max(range(len(acts)),key=lambda i:score(acts[i]))
def live_view(r,roll,fee=None):
    stats=Counter()
    for c in r['build']['items']:stats.update(stat_changes(c))
    for key,v in r['build']['stats'].items():stats[key.removeprefix('stat_')]=v
    data=dict(r,ui={'actions':r['actions']})
    return menu_view(data,stats,roll,reroll_fee(r['wave']['number'],roll,0,stats['reroll_price_reduction']) if fee is None else fee)
def menus(number):
    folder=TRIAL/f'match-{number:03}'
    assert (folder/'verified.json').is_file()
    records=[json.loads(s) for s in (folder/'shop.jsonl').read_bytes().splitlines()]
    w=0
    for r in records:
        if r['phase'] not in ('shop','upgrade'):continue
        if r['wave']['number']!=w:w=r['wave']['number'];roll=0
        view=live_view(r,roll)
        if view[-1]:yield view
        if r['phase']=='shop' and r['selected_role']=='reroll':roll+=1
def sample(seed,native,count):
    rng=random.Random(seed)
    b0,cash0,roll0,fee0,free0,acts0=rng.choice(native)
    w=b0.wave
    if rng.random()<.52:
        free=free0
        cash=max(cash0,round(cash0*rng.uniform(.8,1.7)))
        roll=roll0
        fee=fee0
        acts=[dict(a) for a in acts0]
        if not free:
            acts=[a for a in acts if a['role'] not in ('reroll','next_wave')]
            if fee<=cash and roll<8:acts.append(dict(role='reroll'))
            acts.append(dict(role='next_wave'))
    else:
        free=rng.random()<.23
        roll=0 if free else rng.randrange(0,9)
        fee=reroll_fee(w,roll)
        cash=rng.randint(0,75+21*w)
        unit=18+4*w
        include=not free and rng.random()<.58
        choices=rng.sample(range(12),rng.randint(2,4)-int(include))
        if include:choices.append(12+rng.choices([0,1,2],[7,2,1])[0])
        acts=[simple_action(i,price,free) for i in choices if (price:=(0 if free else unit if i<12 else round((15+3*w)*1.8**(i-12))))<=cash]
        if not free:
            if fee<=cash and roll<8:acts.append(dict(role='reroll'))
            acts.append(dict(role='next_wave'))
    stats=Counter(b0.stats)
    for key,span in [('armor',3),('max_hp',10),('speed',5),('lifesteal',3),('hp_regeneration',3),('ranged_damage',6),('attack_speed',12),('harvesting',10),('dodge',6)]:
        stats[key]=max(0,stats[key]+rng.randint(-span,span))
    stats['max_hp']=max(12,stats['max_hp'])
    guns=b0.guns
    if rng.random()<.25:guns=tuple(rng.randint(1,2 if w<8 else 4) for _ in range(rng.randint(1,6)))
    b=Build(w,guns,stats,b0.items,stats['max_hp'])
    if not free:
        acts=[a for a in acts if not (len(guns)==6 and (tier:=smg_tier((a.get('choice') or {}).get('id',''))) and (tier not in guns or tier==4))]
        if rng.random()<.13:
            # Offer cards with identical HP gain but different next-wave health.
            cost=rng.randint(3,max(cash,3))
            if cost<=cash:
                effects=[dict(key='stat_max_hp',value=3)]
                if rng.random()<.65:effects.append(dict(key='hp_start_next_wave',value=-100))
                acts.append(dict(role='buy',choice=dict(id='item_hp_example',price=cost,effects=effects)))
    if len(acts)<2 or len(acts)>8:return None
    rng.shuffle(acts)
    v=(b,cash,roll,fee,free,acts)
    return encode(*v),teacher(v)
def generate(matches,first,count,device):
    base=[v for i in matches for v in menus(i)]
    x=np.zeros((count,8,WIDTH),np.float32)
    mask=np.ones((count,8),bool)
    y=np.zeros(count,np.int64)
    n=0
    for i in range(count):
        s=sample(first+i,base,count)
        if s is None:continue
        a,j=s
        x[n,:len(a)]=a
        mask[n,:len(a)]=False
        y[n]=j
        n+=1
    print('menus',matches,n,flush=True)
    return [torch.from_numpy(arr[:n]).to(device) for arr in (x,mask,y)]
@torch.inference_mode()
def score(net,rows):
    net.eval()
    logits=torch.cat([net(x,m) for x,m in zip(rows[0].split(512),rows[1].split(512))])
    return float((logits.argmax(-1)==rows[2]).float().mean())
def main():
    start=time.time()
    torch.manual_seed(148)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=ShopTransformer().to(device)
    print('device',device,flush=True)
    train=generate([15,16,17],7900000,94000,device)
    val=generate([18],8100000,6500,device)
    meta=dict(params=sum(p.numel() for p in net.parameters()),device=torch.cuda.get_device_name() if device=='cuda' else device,train=len(train[0]),val=len(val[0]),training_matches=[15,16,17],validation_matches=[18],epochs=18,history=[])
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.02,fused=device=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00085,epochs=meta['epochs'],steps_per_epoch=(len(train[0])+383)//384,pct_start=.12)
    best=-1.
    for e in range(meta['epochs']):
        net.train()
        cum=torch.zeros((),device=device)
        for ix in torch.randperm(len(train[0]),device=device).split(384):
            x,m,y=(d[ix] for d in train)
            opt.zero_grad(set_to_none=True)
            logits=net(x,m)
            loss=F.cross_entropy(logits,y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();sched.step()
            cum+=loss.detach()*len(ix)
        acc=score(net,val)
        rec=dict(epoch=e+1,loss=cum.item()/len(train[0]),val=acc,seconds=round(time.time()-start,1))
        print(rec,flush=True)
        meta['history'].append(rec)
        if acc>best:
            best=acc
            meta['best_epoch']=e+1
            torch.save(net.state_dict(),D/'wr-shop.pt')
        (D/'shop-metrics.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
