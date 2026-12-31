"""Well-Rounded SMG v2, Round 2 movement and offer-level shop."""
import hashlib, sys, json
from pathlib import Path
from v4 import hf_move
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'offline-wr-smg-transformer-v2'
sys.path.insert(0,str(D))
import windows_adapter,wr_policy
ROUND=D/'well_rounded/training/rollouts/round-2'

def pins():
    p=hf_move.pins()
    del p['live_shop.py'],p['shop.pt']
    ref=json.loads((D/'windows-validation/policy.json').read_bytes())
    assert ref['round']==2 and ref['policy']=='transformer'
    for key,h in ref['hashes'].items():
        file=D/key
        if hashlib.sha256(file.read_bytes()).hexdigest()!=h:raise ValueError(key)
        if file.name=='refiner.pt' and p[file.name]!=h:raise ValueError('refiner')
        p[file.name]=h
    for name in ('windows_adapter.py','wr_policy.py','smg_survival.py'):
        p['offer-'+name]=hashlib.sha256((D/name).read_bytes()).hexdigest()
    return p

class Movement(hf_move.Movement):
    def __init__(self,output=None):
        hf_move.HF=ROUND
        super().__init__(output)

class Shop(windows_adapter.Shop):
    def choose(self,menu,state,saved):
        original=wr_policy.decide
        audit={}
        def record(net,view):
            idx,logits=original(net,view)
            audit.update(selected=idx,logits=logits,legal=list(range(len(logits))),
                         button=view[-1][idx]['id'],wave=state['wave']['number'])
            return idx,logits
        wr_policy.decide=record
        try:
            decision=super().choose(menu,state,saved)
        finally:
            wr_policy.decide=original
        if decision is not None:
            with (menu.output/'smg-shop.jsonl').open('a') as log:
                print(json.dumps(audit),file=log)
        return decision
