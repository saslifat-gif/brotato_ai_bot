from train_wr import TRIAL,live_view
from wr_policy import *
from types import SimpleNamespace
import sys
sys.path.extend([str(TRIAL),str(TRIAL/'src')])
from windows_adapter import Shop
def main():
    torch.set_num_threads(1)
    policy=Shop()
    counts=Counter()
    for n in [23,24,25]:
        f=TRIAL/f'match-{n:03}'
        if not (f/'verified.json').exists():continue
        rows=[json.loads(l) for l in (f/'shop.jsonl').read_bytes().splitlines()]
        rows=[r for r in rows if r.get('policy_source')=='hf_smg_shop']
        xs=[json.loads(l) for l in (f/'smg-shop.jsonl').read_bytes().splitlines()]
        assert len(rows)==len(xs)
        for r,q in zip(rows,xs):
            roll=round(q['x'][36]*8)
            fee=round(q['x'][35]*50)
            b,cash,roll,fee,free,acts=live_view(r,roll,fee)
            paid=min(range(roll+1),key=lambda p:abs(reroll_fee(b.wave,p,0,b.stats['reroll_price_reduction'])-fee))
            saved={'paid':paid,'free':int(fee==0)}
            m=SimpleNamespace(stats=b.stats,rejected=set(),_shop_rerolls=roll)
            state={k:r[k] for k in ['phase','wave','build','counters']}
            state['ui']={'actions':r['actions']}
            a=policy.choose(m,state,saved)
            assert a and a['enabled'] and a['name']!='BanButton'
            counts['decisions']+=1
            counts['ghost']+=int((a.get('choice') or {}).get('id')=='item_weird_ghost')
            counts['smg']+=int(bool(smg_tier((a.get('choice') or {}).get('id',''))))
    print('offline adapter',counts)
if __name__=='__main__':main()
