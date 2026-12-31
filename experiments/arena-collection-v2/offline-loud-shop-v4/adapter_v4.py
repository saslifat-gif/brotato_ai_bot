"""Read-only Windows adapter. Return a button or inventory intent, never send input."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import torch
from v4 import loud_move
from v4.rounded_menu import slot
from v4.ui_automation import available_actions
from v4.pair_purchase import enabled_controls, INVENTORY, DIALOG
from common_arena.economy import Build,Market,STATS,SPECIAL_EFFECTS
from policy_v4 import make_net,encode,role,blend,wr


class Screen(Market):
    def cost(self,c):return c['actual_price'] if self.phase=='shop' else 0

    def mask(self):
        allowed=super().mask()
        return [ok and i in self.buttons for i,ok in enumerate(allowed)]


def card(c):
    t=wr.smg_tier(c['id'])
    delta=Counter()
    for effect in c.get('effects',()):
        key=effect['key'].removeprefix('stat_')
        if (key in STATS or key in SPECIAL_EFFECTS) and not effect.get('custom_key') and not effect.get('stat_scaled'):
            if type(effect.get('value')) in (int,float):delta[key]+=effect['value']
    return dict(id=c['id'],tier=t-1 if t else c.get('tier',0),weapon='weapon_smg' if t else '',
        base=c.get('base_value',0),delta=delta,locked=bool(c.get('locked')),actual_price=c.get('price',0))


def screen(q,paid,free,events=(),observed_cap=None):
    """Only visible data. Do not infer a cap from nominal max HP after purchase."""
    raw=q['build'];phase=q['phase'];w=q['wave']['number']
    if raw['character_id']!='character_loud' or phase not in ('shop','upgrade','item_found'):
        raise ValueError('Expected Loud shop, level up or crate')
    b=Build.__new__(Build); b.cash=q['counters']['materials'];b.limit=raw.get('weapon_slots') or 6
    b.stats=Counter({k.removeprefix('stat_'):v for k,v in raw['stats'].items()})
    b.items=Counter(c['id'] for c in raw['items']);b.weapons=[]
    b.hp_cap=raw.get('hp_cap') or observed_cap or 99999999
    if b.items['item_handcuffs'] and b.hp_cap==99999999:raise ValueError('Missing observed Handcuffs cap')
    for key in ('torture','lose_hp_per_second','recycling_gains','reroll_price_reduction'):
        b.stats[key]=sum(card(c)['delta'][key] for c in raw['items'])
    for g in raw['weapons']:
        t=wr.smg_tier(g['id'])
        if not t or len(b.weapons)>=6:raise ValueError('Expected at most six SMGs')
        b.weapons.append(('weapon_smg',t-1))
    m=Screen.__new__(Screen);m.build=b;m.wave=w;m.phase=phase;m.events=events;m.paid=paid;m.free=free
    m.cards=[];m.buttons={}
    locks={slot(a['id']):a for a in available_actions(q,'lock') if a['name']=='LockButton'}
    pick={'shop':'buy','upgrade':'upgrade_choice','item_found':'take_item'}[phase]
    for a in available_actions(q,pick):
        if phase=='shop' and a['name']!='BuyButton':continue
        c=a.get('choice');i=len(m.cards)
        if not c or i>=4 or (c['id'].startswith('weapon_') and not wr.smg_tier(c['id'])):continue
        m.cards.append(card(c))
        if phase!='shop' or (c.get('affordable') and c.get('price',-1)>=0):m.buttons[i]=a
        if slot(a['id']) in locks:m.buttons[6+i]=locks[slot(a['id'])]
    for i,kind in [(4,'reroll'),(5,'recycle_item' if phase=='item_found' else 'next_wave')]:
        acts=available_actions(q,kind)
        if len(acts)==1:m.buttons[i]=acts[0]
    if phase=='shop':
        cells=[a for a in enabled_controls(q) if INVENTORY.fullmatch(a['path'])]
        names=[g['id'] for g in raw['weapons']]
        if Counter(c.get('item') for c in cells)==Counter(names) and len({c['path'] for c in cells})==len(cells):
            for i,name in enumerate(names):
                c=next(c for c in cells if c['item']==name);cells.remove(c)
                for k in (10,16):m.buttons[k+i]=dict(role='inventory',path=c['path'],item=name)
    return m


class Policy:
    def __init__(self,folder=Path(__file__).resolve().parent/'trained'):
        self.net=make_net(wr.ShopTransformer());path=folder/'shop-v4.pt'
        meta=json.loads((folder/'trained.json').read_bytes())
        if sha256(path.read_bytes()).hexdigest()!=meta['hashes'][path.name]:raise ValueError('Shop weight mismatch')
        self.net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
        self.net.eval().requires_grad_(False)

    @torch.inference_mode()
    def decide(self,m):
        if not any(m.mask()):return None
        ids,x,v=encode(m);mask=torch.zeros(1,len(ids),dtype=torch.bool)
        scores=blend(self.net(torch.tensor([x],dtype=torch.float32),mask),torch.tensor([v]),mask)[0]
        if not scores.isfinite().all():raise ValueError('Invalid decision scores')
        i=ids[int(scores.argmax())]
        return dict(action=i,role=role(m,i),button=m.buttons[i],scores=dict(zip(ids,scores.tolist())))


def confirm_inventory(intent,previous,current):
    """Resolve a two-stage inventory request only on the same item's enabled popup."""
    if not intent or intent['role'] not in ('sell','combine'):return None
    if any(q['phase']!='shop' or q['build']['character_id']!='character_loud' for q in (previous,current)):return None
    if previous['wave']['number']!=current['wave']['number'] or previous['counters']['materials']!=current['counters']['materials']:return None
    guns=lambda q:[w['id'] for w in q['build']['weapons']]
    if guns(previous)!=guns(current):return None
    name=intent['button']['item']
    if not wr.smg_tier(name) or name not in guns(current):return None
    if intent['role']=='combine' and (guns(current).count(name)<2 or wr.smg_tier(name)==4):return None
    buttons=('RecycleButton','SellButton','DiscardButton') if intent['role']=='sell' else ('CombineButton','MergeButton')
    matches=[c for c in enabled_controls(current) if c.get('item')==name and c['path'] in {DIALOG+x for x in buttons}]
    return matches[0] if len(matches)==1 else None
