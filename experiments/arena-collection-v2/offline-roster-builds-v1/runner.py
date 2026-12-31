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

def offers(menu):
    b=menu.build;free=menu.phase!='shop'
    guns=tuple(t+1 for k,t in b.weapons)
    build=shop.Build(menu.wave,guns,b.effective(),b.items,b.hp)
    mask=menu.mask()
    options=[];indices=[]
    for i,card in enumerate(menu.cards):
        if not mask[i] or not card or (card['weapon'] and card['weapon'] not in b.allowed):continue
        key='weapon_smg_'+str(card['tier']+1) if card['weapon'] else card['id']
        effects=[dict(key=k if k in shop.SIDE else 'stat_'+k,value=v) for k,v in card['delta'].items()]
        choice=dict(id=key,effects=effects,price=menu.cost(card),locked=card['locked'])
        options.append(dict(role='upgrade_choice' if free else 'buy',choice=choice));indices.append(i)
    if mask[4] and not free and menu.paid<8:
        options.append(dict(role='reroll'));indices.append(4)
    if mask[5]:
        options.append(dict(role='next_wave'));indices.append(5)
    assert indices and len(indices)<=6,(menu.phase,menu.cards,mask)
    encoded=shop.encode(build,b.cash,menu.paid,menu.fee,free,options)
    # Tailor the three unrelated late-item flags to character-specific offers.
    start=len(shop.KEYS)+10+len(shop.DELTA)+4+6
    for row,index in zip(encoded,indices):
        c=menu.cards[index] if index<4 else None
        if not c:continue
        d=c['delta']
        row[start+1]=d['drain']
        row[start+2]=(d['structures'] or d['explosion_size']/25)
        row[start+3]=(list(b.allowed).index(c['weapon']) if c['weapon'] else 0)
    return indices,encoded
def pack(rows):
    return [torch.stack(q) if isinstance(q[0],torch.Tensor) else torch.tensor(q) for q in zip(*rows)]
