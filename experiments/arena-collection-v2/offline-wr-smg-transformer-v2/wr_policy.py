"""Offline Well-Rounded SMG shop. One token per legal button, signed effects and prices."""
import json,torch
from pathlib import Path
from collections import Counter
from torch import nn
from smg_survival import STATS,SPECIAL,stat_changes,smg_tier,reroll_fee,Build
D=Path(__file__).resolve().parent
KEYS=STATS+SPECIAL
SCALE=(15,40,40,30,80,70,10,10,10,30,20,40,40,12,2,50,2,40,100,50)
DELTA=(2,6,6,5,30,4,2,3,2,4,4,7,7,3,1,30,1,15,20,10)
SPECIALS='snail ugly_tooth baby_with_a_beard community_support silver_bullet tardigrade vigilante_ring crown coupon giant_belt piggy_bank dangerous_bunny handcuffs ricochet glass_cannon sharp_bullet bandana scope sad_tomato shackles adrenaline tree bag hunting_trophy'.split()
SIDE='hp_start_next_wave lose_hp_per_second minimum_weapon_cooldowns extra_elite_next_wave_chance hp_cap number_of_enemies enemy_health items_price free_rerolls xp_gain damage_against_bosses speed_cap'.split()
SS=[100,1,1,20,50,10,10,10,1,10,20,30]
CARDS=dict(max_hp=3,armor=1,dodge=3,speed=3,hp_regeneration=2,lifesteal=1,percent_damage=5,attack_speed=5,ranged_damage=2,range=15,crit_chance=3,harvesting=5)
def side(c):
    d=Counter()
    for e in c.get('effects',[]):
        v=e.get('value')
        if type(v) in (float,int):d[e.get('key')]+=v
    return d
def encode(b,cash,roll,fee,free,acts):
    state=[b.stats[k]/v for k,v in zip(KEYS,SCALE)]+[b.wave/20,cash/300,b.hp/75,roll/6,fee/50,float(free)]+[b.guns.count(i)/6 for i in range(1,5)]
    result=[]
    for a in acts:
        c=a.get('choice') or {}
        name=c.get('id','')
        d=stat_changes(c)
        tier=smg_tier(name)
        price=0 if free else fee if a['role']=='reroll' else c.get('price',0)
        eff=side(c)
        row=[d[k]/v for k,v in zip(KEYS,DELTA)]+[tier==i for i in range(1,5)]
        row.extend([a['role']=='reroll',a['role']=='next_wave',price/150,price/max(1,cash),tier in b.guns,len(b.guns)==6])
        row.extend(name=='item_'+i for i in SPECIALS)
        row.extend(eff[k]/v for k,v in zip(SIDE,SS))
        row.extend([b.items.get(name,0)/3, bool(c.get('locked')), (cash-price)/100, any(e.get('custom_key') or e.get('stat_scaled') for e in c.get('effects',[]))])
        result.append(state+row)
    return result
WIDTH=100
class ShopTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(WIDTH,112)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(112,4,317,0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2))
        self.head=nn.Sequential(nn.LayerNorm(112),nn.Linear(112,1))
    def forward(self,x,mask):
        x=self.input(x.clamp(-4,4))
        for block in self.blocks:x=block(x,src_key_padding_mask=mask)
        return self.head(x).squeeze(-1).float().masked_fill(mask,-1e6)
def load():
    net=ShopTransformer()
    net.load_state_dict(torch.load(D/'wr-shop.pt',map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False)
def menu_view(state,stats,roll,fee,rejected=()):
    build=state['build']
    assert build['character_id']=='character_well_rounded'
    guns=tuple(smg_tier(g['id']) for g in build['weapons'])
    if not guns or not all(guns):raise ValueError('Expected SMGs only')
    b=Build(state['wave']['number'],guns,Counter(stats),Counter(i['id'] for i in build['items']),max(1,stats.get('max_hp',0)))
    cash=state['counters']['materials']
    free=state['phase']=='upgrade'
    acts=[]
    for a in state['ui']['actions']:
        if not a.get('enabled') or not a['id'].startswith('/'):continue
        role=a['role']
        if role==('upgrade_choice' if free else 'buy'):
            c=a.get('choice')
            if not c:continue
            if not free:
                if a['name']!='BuyButton' or not c.get('affordable') or not 0<=c.get('price',-1)<=cash:continue
                if (a['id'],c['id'],cash) in rejected:continue
                if c['id'].startswith('weapon_') and not smg_tier(c['id']):continue
            acts.append(a)
        elif not free and (role=='next_wave' or (role=='reroll' and roll<8 and fee<=cash)):acts.append(a)
    return b,cash,roll,fee,free,acts
@torch.inference_mode()
def decide(net,view):
    x=encode(*view)
    logits=net(torch.tensor([x],dtype=torch.float32),torch.zeros((1,len(x)),dtype=torch.bool))[0]
    if not torch.isfinite(logits).all():raise ValueError('Invalid scores')
    return int(logits.argmax()),logits.tolist()
class Shop:
    """Adapter for recorded menus and the existing Windows Shop.choose interface."""
    def __init__(self):
        self.net=load()
        self.steps=0
    def choose(self,menu,state,saved):
        if state['phase'] not in ('shop','upgrade'):return None
        saved=saved or {}
        roll=0 if state['phase']=='upgrade' else menu._shop_rerolls
        fee=reroll_fee(state['wave']['number'],saved.get('paid',roll),saved.get('free',0),menu.stats.get('reroll_price_reduction',0))
        view=menu_view(state,menu.stats,roll,fee,menu.rejected)
        if not view[-1]:return None
        idx,logits=decide(self.net,view)
        self.steps+=1
        return dict(view[-1][idx],_policy_source='wr_offer_transformer',_policy_score=logits[idx])
def simple_action(i,price,free):
    if i in (15,16):return dict(role='reroll' if i==15 else 'next_wave')
    if i>=12:c=dict(id='weapon_smg_'+str(i-11),effects=[])
    else:
        key=list(CARDS)[i]
        c=dict(id='upgrade_'+key,effects=[dict(key='stat_'+key,value=CARDS[key])])
    return dict(role='upgrade_choice' if free else 'buy',choice=dict(c,price=price))
