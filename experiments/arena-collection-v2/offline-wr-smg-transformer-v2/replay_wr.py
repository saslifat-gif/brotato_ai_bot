"""Compare decisions on archived native D5 screens without calling the game."""
from train_wr import TRIAL,teacher,live_view
from wr_policy import *
from types import SimpleNamespace

def key(a):
    return (a.get('choice') or {}).get('id',a['role'])
def run():
    torch.set_num_threads(1)
    policy=Shop()
    results=[]
    for number in [23,24,25]:
        folder=TRIAL/f'match-{number:03}'
        if not (folder/'verified.json').is_file():continue
        config=json.loads((folder/'settings.json').read_bytes())
        assert config['difficulty']==5 and config['character']=='character_well_rounded'
        rows=[json.loads(l) for l in (folder/'shop.jsonl').read_bytes().splitlines()]
        rows=[r for r in rows if r.get('policy_source')=='hf_smg_shop']
        inputs=[json.loads(l) for l in (folder/'smg-shop.jsonl').read_bytes().splitlines()]
        assert len(inputs)==len(rows),(number,len(rows),len(inputs))
        for r,q in zip(rows,inputs):
            assert r['selected_id']==q['button']
            roll=round(q['x'][36]*8)
            fee=round(q['x'][35]*50)
            view=live_view(r,roll,fee)
            b,cash,roll,fee,free,acts=view
            assert len(acts)>0
            before=next(a for a in r['actions'] if a['id']==r['selected_id'])
            idx,logits=decide(policy.net,view)
            after=acts[idx]
            label=acts[teacher(view)]
            assert after['enabled'] and after['name']!='BanButton'
            effects=lambda a:side(a.get('choice') or {})
            ghost=any(key(a)=='item_weird_ghost' for a in acts)
            results.append(dict(match=number,wave=b.wave,cash=cash,phase=r['phase'],before=key(before),after=key(after),teacher=key(label),ghost_offered=ghost,old_hp_penalty=effects(before)['hp_start_next_wave']<0,new_hp_penalty=effects(after)['hp_start_next_wave']<0,old_matches=before['id']==label['id'],new_matches=after['id']==label['id'],same=before['id']==after['id'],smg_offered=any(smg_tier(key(a)) for a in acts),old_smg=bool(smg_tier(key(before))),new_smg=bool(smg_tier(key(after)))))
    counts=Counter()
    for r in results:
        counts.update({k:int(v) for k,v in r.items() if type(v)==bool})
    report=dict(menus=len(results),by_match=Counter(r['match'] for r in results),counts=counts,records=results)
    print(report['by_match'],counts)
    (D/'replay-wr.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
