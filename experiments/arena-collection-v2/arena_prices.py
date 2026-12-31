"""Compare selected shop transactions with matching scale-one arena formulas."""
from arena_audit import OUT,load,write
from collections import Counter

def audit(folder):
    rolls=Counter()
    records=load(folder,"shop")
    for r,n in zip(records,records[1:]):
        wave=r['wave']['number']
        role=r['selected_role']
        if role not in ('buy','reroll'):
            continue
        assert wave==n['wave']['number']
        cost=r['counters']['materials']-n['counters']['materials']
        item='reroll'
        price=sim=''
        if role=='buy':
            c,=[a['choice'] for a in r['actions'] if a['id']==r['selected_id']]
            item=c['id']
            price=c['price']
            if c['base_id']=='weapon_slingshot':
                sim=round((15+3*wave)*1.8**c['tier'])
        else:
            rolls[wave]+=1
            sim=3*wave//4+rolls[wave]*max(1,2*wave//5)
        yield dict(run=folder,wave=wave,item=item,displayed=price,delta=cost,
                   arena=sim,excess=sim-cost if sim!='' else '')

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    rows=[]
    for folder in ['Nightmare-Dots','trial-local/match-one']:
        part=list(audit(folder))
        rows.extend(part)
        print(folder,'price discrepancies',sum(r['displayed']!=r['delta'] for r in part if r['displayed']!=''))
        for item in ['weapon_slingshot_1','reroll']:
            subset=[r for r in part if r['item']==item]
            print(item,len(subset),'observed',sum(r['delta'] for r in subset),
                  'arena',sum(r['arena'] for r in subset),'differences',[r['excess'] for r in subset])
    write('prices.csv',rows)
