"""Well-Rounded SMG. Score each actual offer with a separate trained Transformer."""
import json,torch,hashlib
from torch import nn
from collections import Counter
from pathlib import Path
from brotato_ai.ui.smg_survival import Build, STATS,SPECIAL,stat_changes,smg_tier,reroll_fee
from v4.ui_automation import available_actions
from v4.rounded_menu import label
MODEL=Path(__file__).resolve().parent.parent/'rounded-smg.pt'
KEYS=STATS+SPECIAL
SCALE=(15,40,40,30,80,70,10,10,10,30,20,40,40,12,2,50,2,40,100,50)
DELTA=(2,6,6,5,30,4,2,3,2,4,4,7,7,3,1,30,1,15,20,10)
def encode(b,cash,roll,fee,free,acts):
    state=[b.stats[k]/v for k,v in zip(KEYS,SCALE)]+[b.wave/20,cash/300,b.hp/75,roll/6,fee/50,float(free)]+[b.guns.count(i)/6 for i in range(1,5)]
    out=[]
    for a in acts:
        c=a.get('choice') or {}
        name=c.get('id','')
        d=stat_changes(c)
        tier=smg_tier(name)
        price=0 if free else c.get('price',0)
        row=[d[k]/v for k,v in zip(KEYS,DELTA)]+[tier==i for i in range(1,5)]
        row.extend([a['role']=='reroll',a['role']=='next_wave',price/150,price/max(1,cash),tier in b.guns,len(b.guns)==6])
        row.extend([name=='item_'+i for i in ('snail','ugly_tooth','baby_with_a_beard','community_support','silver_bullet','tardigrade','vigilante_ring','crown','coupon','giant_belt')])
        out.append(state+row)
    return out
class ShopTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(70,64)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(64,4,144,0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2))
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
    def forward(self,x,mask):
        x=self.input(x.clamp(-4,4))
        for block in self.blocks:x=block(x,src_key_padding_mask=mask)
        return self.head(x).squeeze(-1).masked_fill(mask,-1e6)
class Shop:
    def __init__(self):
        self.net=ShopTransformer()
        self.net.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True))
        self.net.eval().requires_grad_(False)
        self.steps=0
    @torch.inference_mode()
    def choose(self,menu,state,saved):
        if state['build']['character_id']!='character_well_rounded':raise ValueError('Unexpected character')
        w=state['wave']['number']
        guns=tuple(smg_tier(g['id']) for g in state['build']['weapons'])
        if not guns or not all(guns):raise ValueError('Unexpected SMG inventory')
        b=Build(w,guns,menu.stats,Counter(i['id'] for i in state['build']['items']),menu.stats['max_hp'] or menu.hp)
        cash=state['counters']['materials']
        free=state['phase']=='upgrade'
        roll=0 if free else menu._shop_rerolls
        saved=saved or {}
        fee=reroll_fee(w,saved.get('paid',roll),saved.get('free',0),menu.stats['reroll_price_reduction'])
        acts=[]
        for a in available_actions(state,'upgrade_choice' if free else 'buy'):
            c=a.get('choice')
            if not c or not a['id'].startswith('/'):continue
            if not free and (a['name']!='BuyButton' or not c.get('affordable') or not 0<=c.get('price',-1)<=cash or (a['id'],c['id'],cash) in menu.rejected or b.score(c)<=0):continue
            acts.append(a)
        if not free:
            if roll<8 and fee<=cash:acts+=available_actions(state,'reroll')[:1]
            acts+=available_actions(state,'next_wave')[:1]
        if not acts:return None
        x=encode(b,cash,roll,fee,free,acts)
        logits=self.net(torch.tensor([x],dtype=torch.float32),torch.zeros((1,len(acts)),dtype=torch.bool))[0]
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite SMG scores')
        i=int(logits.argmax())
        self.steps+=1
        with (menu.output/'smg-shop.jsonl').open('a') as f:
            print(json.dumps(dict(wave=w,x=x,legal=list(range(len(acts))),selected=i,logits=logits.tolist(),button=acts[i]['id'],offers=[(a.get('choice') or {}).get('id',a['role']) for a in acts])),file=f)
        return label(acts[i],'smg_transformer',float(logits[i]))
