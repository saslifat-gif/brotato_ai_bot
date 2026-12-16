"""Read-only snapshot of local Brotato shop offers and rolling autosaves."""
import json,os
from pathlib import Path
from collections import Counter
root=Path(r'C:\ml\brotato')
def key(name):
    n=5381
    for c in name:n=(n*33+ord(c))&0xffffffff
    return str(n)
stats=['stat_attack_speed','stat_ranged_damage','stat_percent_damage','stat_crit_chance']
def save_records():
    for f in (Path(os.environ['APPDATA'])/'Brotato').glob('765*/run_v3_2*'):
        try:
            d=json.loads(f.read_text(encoding='utf8'))['current_run_state']
            if not d.get('has_run_state') or d.get('is_coop_run'):continue
            p=d['players_data'][0]
            if p['current_character']!='character_well_rounded':continue
            yield dict(time=f.stat().st_mtime,w=d['current_wave'],cash=p['gold'],stats=[p['effects'].get(key(k)) for k in stats],
                       weapons=sorted(x['my_id'] for x in p['weapons']),items=sorted(x['my_id'] for x in p['items']),
                       offers=sorted(x[0]['my_id'] for x in d['shop_items'][0] if x),paid=d['paid_reroll_count'][0],free=d['free_rerolls'][0],
                       reduction=p['effects'].get(key('reroll_price_reduction'),0),upgrades=p['upgrades_taken'])
        except (KeyError,ValueError,IndexError,OSError,TypeError): continue
def records(name,f):
    last=0
    episode=0
    for line in f.open(encoding='utf8'):
        if not line.endswith('\n'):continue
        r=json.loads(line)
        if r['phase'] not in ('shop','upgrade'):continue
        w=int(r['wave']['number'])
        if w<last:episode+=1
        last=w
        opts=[]
        for a in r['actions']:
            c=a.get('choice') or {}
            if a['name']!='BuyButton' and a['role']!='upgrade_choice':continue
            if 'id' not in c:continue
            effects=c.get('effects',[])
            values=[sum(e.get('value',0) for e in effects if e.get('key')==k and not e.get('custom_key')) for k in stats]
            opts.append([c['id'],c.get('price',-1),*values,bool(a['enabled'])])
        act=r['actions'][r['selected_index']]
        yield dict(run=name+'-'+str(episode),time=r['timestamp'],w=w,cash=r['counters']['materials'],phase=r['phase'],role=r['selected_role'],
                   chosen=(act.get('choice') or {}).get('id',r['selected_role']),weapons=sorted(x['id'] for x in r['build']['weapons']),
                   items=sorted(x['id'] for x in r['build']['items']),opts=opts)
def collect():
    saves=list(save_records())
    rows=[]
    for name in ['v4-shop-v3-1216','v4-shop-v3-1216-b','v4-glass-1216','combat-resume-20261216-143224']:
        f=root/'reports'/name/'shop.jsonl'
        if f.exists():rows.extend(records(name,f))
    return {'saves':saves,'rows':rows}
if __name__=='__main__':print(json.dumps(collect(),separators=(',',':')))
