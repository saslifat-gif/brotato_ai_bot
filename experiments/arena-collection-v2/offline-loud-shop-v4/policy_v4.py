"""One token per legal action; compatible first 100 features with Loud v3."""
from collections import Counter
import torch
from torch import nn
import wr_policy as wr
from prior import scores

ROLES=('buy','upgrade_choice','take_item','reroll','next_wave','recycle_item','lock','unlock','combine','sell')
WIDTH=100+len(ROLES)+6+18


def make_net(parent):
    model=wr.ShopTransformer()
    model.load_state_dict(parent.state_dict())
    first=nn.Linear(WIDTH,model.input.out_features)
    with torch.no_grad():
        first.weight.zero_()
        first.weight[:,:100].copy_(model.input.weight)
        first.bias.copy_(model.input.bias)
    model.input=first
    return model


def role(m,i):
    if i<4:return {'shop':'buy','upgrade':'upgrade_choice','item_found':'take_item'}[m.phase]
    if i==4:return 'reroll'
    if i==5:return 'recycle_item' if m.phase=='item_found' else 'next_wave'
    if i<10:return 'unlock' if m.cards[i-6]['locked'] else 'lock'
    return 'combine' if i<16 else 'sell'


def encode(m):
    b=m.build; stats=b.effective();guns=tuple(t+1 for _,t in b.weapons)
    build=wr.Build(m.wave,guns,stats,b.items,b.hp)
    ids=[i for i,ok in enumerate(m.mask()) if ok]
    assert ids
    tokens=[]; extras=[]; values=scores(m)
    held=sum(bool(c and c['locked']) for c in m.cards)
    inventory=[t/4 for t in sorted(guns)]+[0.]*(6-len(guns))
    for i in ids:
        kind=role(m,i)
        c=m.cards[i] if i<4 else m.cards[i-6] if 6<=i<10 else None
        tier=guns[(i-10)%6] if i>=10 else 0
        d=c['delta'] if c else Counter()
        key=c['id'] if c else f'weapon_smg_{tier}' if tier else ''
        price=m.cost(c) if c else 0
        effects=[dict(key=k if k in wr.SIDE else 'stat_'+k,value=v) for k,v in d.items()]
        tokens.append(dict(role=kind,choice=dict(id=key,effects=effects,price=price,locked=bool(c and c['locked']))))
        refund=b.refund(i-16,m.wave) if i>=16 else 0
        # Explicit effect-presence bits preserve the raw zero-valued HP cap.
        extra=[kind==k for k in ROLES]+inventory+[
            held/4, m.free/3, (19-m.wave)/19, b.stats['max_hp']/100,
            b.hp_cap<99999999, min(2,b.hp_cap/100), stats['torture']/5,
            stats['lose_hp_per_second'], 'hp_cap' in d, d['torture']/5,
            tier/4, guns.count(tier)/6, refund/100, price>b.cash,
            bool(c and not b.legal(c)),(b.cash-price+refund)/300,
            sum(e['role'] in ('lock','unlock') for e in m.events)/4,values[i]/150]
        extras.append(extra)
    rows=wr.encode(build,b.cash,m.paid,m.fee,m.phase!='shop',tokens)
    features=[a+e for a,e in zip(rows,extras)]
    assert len(features[0])==WIDTH
    return ids,features,[values[i] for i in ids]


def blend(logits,values,pad):
    # Finite residual planner, no special-item veto. Only unavailable actions are masked.
    return (values.clamp(-360,450)/20 + .24*logits).masked_fill(pad,-1e4)
