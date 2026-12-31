"""Offline adapter for the existing Well-Rounded checkpoint and campaign v1.1."""
import sys,os,json,time,hashlib,inspect,textwrap,random
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
CODE=D
root=D.parent
trial=root/'trial-marathon'
base=root/'offline-wr-joint-v3/pilot1'
T,E=15111001,15121001
NT,NE=12,6
sys.path[:0]=[str(D),str(trial),str(trial/'src'),str(root)]
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from v4 import wr_v2 as control
from v4.hf_move import LivePredictor,live_refiner
import wr_policy as shop
import common_arena
common_arena.ROOT=root
from common_arena.campaign import Campaign
from common_arena.encounters import REFERENCES
assert REFERENCES[5]==21
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    t=p.with_suffix('.new')
    t.write_text(json.dumps(x));t.replace(p)
def weights(f):
    return torch.load(f,map_location='cpu',weights_only=True)
def policies(updated=False):
    m=control.Movement()
    net=shop.load()
    parts=dict(temporal=m.model,jepa=m.jepa,refiner=m.refiner,shop=net)
    for name,part in parts.items():
        f=('wr-shop' if name=='shop' else name)+'.pt'
        path=(D/'trained' if updated else base)/f
        assert digest(path)==read(path.parent/'trained.json')['hashes'][f]
        part.load_state_dict(weights(path),strict=True)
        part.eval()
    return m,net,parts

# Retain the original observation encoder, temporal state, HP adjustment and MPC.
# Store sampled pre-MPC actions and logits, so updates use the sampling distribution.
def instrument():
    s=textwrap.dedent(inspect.getsource(LivePredictor.predict))
    marker='self.lib.pressure(cost.numpy(),params,report)'
    assert s.count(marker)==1
    s=s.replace(marker,'if self.store: raw=cost.clone()\n    '+marker)
    marker='b=self.lib.choose_live(a,probs.numpy(),self.diag)'
    assert s.count(marker)==1
    s=s.replace(marker,marker+'\n    if self.store: self.row=(x[0],h[0],near[0],base[0],raw[0],cost[0],a)')
    ns=LivePredictor.predict.__wrapped__.__globals__.copy()
    exec(s,ns)
    return ns['predict']
predict=instrument()
def offers(menu):
    b=menu.build;free=menu.phase!='shop'
    guns=tuple(t+1 for k,t in b.weapons)
    build=shop.Build(menu.wave,guns,b.effective(),b.items,b.hp)
    mask=menu.mask()
    options=[];indices=[]
    for i,card in enumerate(menu.cards):
        if not mask[i] or not card or card['weapon'] not in ('','weapon_smg'):continue
        key='weapon_smg_'+str(card['tier']+1) if card['weapon'] else card['id']
        effects=[dict(key=k if k in shop.SIDE else 'stat_'+k,value=v) for k,v in card['delta'].items()]
        choice=dict(id=key,effects=effects,price=menu.cost(card),locked=card['locked'])
        options.append(dict(role='upgrade_choice' if free else 'buy',choice=choice));indices.append(i)
    if mask[4] and not free and menu.paid<8:
        options.append(dict(role='reroll'));indices.append(4)
    if mask[5]:
        options.append(dict(role='next_wave'));indices.append(5)
    assert indices and len(indices)<=6,(menu.phase,menu.cards,mask)
    return indices,shop.encode(build,b.cash,menu.paid,menu.fee,free,options)
def vf(game,w):
    b=game.build;s=b.effective()
    return [w/20,b.cash/400,b.level/25,b.bank/100,len(b.weapons)/6,sum(t+1 for k,t in b.weapons)/24,
            *[s[k]/scale for k,scale in zip('max_hp armor dodge lifesteal speed hp_regeneration ranged_damage percent_damage attack_speed harvesting range crit_chance number_of_enemies pickup_range'.split(),(75,15,30,10,20,10,20,40,70,65,100,25,30,40))]]
def pack(rows):
    return [torch.stack(q) if isinstance(q[0],torch.Tensor) else torch.tensor(q) for q in zip(*rows)]
@torch.inference_mode()
def play(arg):
    phase,seed=arg
    dest=D/f'{phase}-{seed}'
    training=phase=='train'
    start=time.monotonic()
    if dest.with_suffix('.json').exists():return 'cached '+dest.name
    m,net,_=policies(phase=='after')
    game=Campaign(23,seed,20)
    assert game.build.danger==5 and game.build.weapons==[('weapon_smg',0)]
    gen=torch.Generator().manual_seed(seed)
    mv=[];menus=[];states={};decisions=0;overrides=0;score=0;last=0;lastmenu=0
    while game.phase!='done':
        w=game.battle.wave
        if last!=w:
            last=w;step=0;torch.manual_seed(seed*23+w)
            states[w]=dict(before=vf(game,w),reward=0.)
            save(dest.with_suffix('.status'),[w,decisions,round(time.monotonic()-start,1)])
        if game.phase=='combat':
            m.store=training and step%8==(w+seed)%8
            state=game.battle.state
            state['published_at_ms']=round(1000*decisions/24)+1
            action=int(predict(m,state,game.previous)[0])
            if m.store:mv.append((*m.row,w,step,game.battle.damage,game.battle.income))
            decisions+=1;step+=1
        else:
            if w!=lastmenu:
                lastmenu=w;states[w]['menu']=vf(game,w)
            ids,x=offers(game.menu)
            features=torch.zeros(6,shop.WIDTH)
            features[:len(x)]=torch.tensor(x)
            mask=torch.arange(6)>=len(x)
            logits=net(features[None],mask[None])[0]
            a=int(torch.multinomial((logits/.85).softmax(0),1,generator=gen)) if training else int(logits.argmax())
            assert not mask[a]
            action=ids[a]
            if training and len(ids)>1:menus.append((features,mask,a,logits,w))
        reward=game.step(action)
        score+=reward;states[w]['reward']+=reward
    if training:
        torch.save(dict(move=pack(mv),shop=pack(menus),states=states),dest.with_suffix('.pt'))
    rec=game.describe()
    rec.update(score=score,steps=decisions,seconds=round(time.monotonic()-start,1),phase=phase)
    save(dest.with_suffix('.json'),rec)
    return [phase,seed,w,game.outcome,decisions,len(game.events),rec['seconds']]
