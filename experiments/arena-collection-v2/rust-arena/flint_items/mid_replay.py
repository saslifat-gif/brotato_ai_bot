"""Offline, independent rescoring of real recorded screens, not a new match."""
from midgame import *
from types import SimpleNamespace as NS
d=D.parents[1]/'trial-marathon/match-046'
def read(k):return [json.loads(line) for line in (d/k).read_bytes().splitlines()]
menus,logs=read('shop.jsonl'),read('flint-shop.jsonl')
assert len(menus)==len(logs)
results=[]
for r,q in zip(menus,logs):
    w=q['wave']
    if w not in (6,7):continue
    if r['phase']!='upgrade' and q['choice']!='item_weird_ghost':continue
    assert q['button']==r['selected_id'] and q['tiers']==[2]*6
    z=NS(weapons=[(m.FLINT,1)]*6,transition=6,mid_variant=True,cash=q['cash'],
         stats=Counter(q['stats']),hp=q['stats']['max_hp'],mid_audit=Counter(),pending=None,trial_calls=0,comfort=q['comfortable'])
    z.effective=lambda:z.stats
    cards=[]
    for a in r['actions']:
        if a['name'] not in ['ChooseButton','BuyButton'] or not a['enabled']:continue
        c=a['choice']
        if c['category']=='weapon' or not c.get('affordable',True):continue
        delta=Counter()
        for e in c['effects']:
            if not e.get('custom_key') and not e.get('stat_scaled'):delta[e['key'].removeprefix('stat_')]+=e['value']
        cards.append(dict(id=c['id'],kind=c['category'],delta=delta,weapon='',price=c.get('price',0)))
    assert [i for i in q['legal'] if i<4]==list(range(len(cards)))
    assert cards[q['selected']]['id']==q['choice']
    # Wave 7 shop has two earlier paid rerolls. No upgrade rerolls on either wave.
    paid=2 if r['phase']=='shop' else 0
    fee=m.economy.reroll_fee(w,paid,0,0)
    menu=NS(phase=r['phase'],cards=cards,build=z,wave=w,fee=fee,paid=paid,cost=lambda c:c['price'])
    i=plan(menu,q['legal'],q['logits'],'loud')
    proposed=cards[i]['id'] if i<4 else ('reroll' if i==4 else 'leave')
    results.append(dict(wave=w,was=q['choice'],would_pick=proposed,fee=fee))
print(results)
with (OUT/'native-rescore.json').open('x') as stream:json.dump(results,stream,indent=1)
