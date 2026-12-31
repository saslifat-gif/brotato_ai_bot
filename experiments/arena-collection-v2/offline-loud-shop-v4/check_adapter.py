"""Use recorded screens without clicks, plus synthetic inventory dialogs."""
from campaign_v4 import r, D, torch, PINS
import json,copy,time,statistics
from collections import Counter
from adapter_v4 import Policy,screen,confirm_inventory,role,DIALOG


def name(decision):
    return (decision['button'].get('choice') or {}).get('id') or decision['role']


def test():
    actor=Policy();reports=[];checks=Counter();latency=[]
    for num in (44,45):
        rows=[json.loads(line) for line in (r.trial/f'match-{num:03}/shop.jsonl').read_bytes().splitlines()]
        from ref.live_rank import RollLedger
        ledger=RollLedger();cap=None;wave=0
        for row in rows:
            state=dict(row,ui=dict(actions=row['actions']))
            if row['phase']!='shop':continue
            w=row['wave']['number']
            if wave!=w:wave=w;attempts=0
            paid,free,_=ledger.observe(state,attempts,None)
            m=screen(state,paid,free,observed_cap=cap)
            begin=time.perf_counter();decision=actor.decide(m);latency.append((time.perf_counter()-begin)*1000)
            assert decision and m.mask()[decision['action']]
            assert decision['button'].get('enabled') and decision['button']['name']!='BanButton'
            checks['shops']+=1;checks[decision['role']]+=1
            actual=next(a for a in row['actions'] if a['id']==row['selected_id'])
            c=actual.get('choice') or {};key=c.get('id')
            if actual['role']=='reroll':attempts+=1
            if key in ('item_handcuffs','item_torture'):
                i=next(i for i,a in m.buttons.items() if a['id']==actual['id'])
                assert i in decision['scores']
                report=dict(match=num,wave=w,key=key,nominal=m.build.stats['max_hp'],choice=name(decision),role=decision['role'],scores=decision['scores'])
                reports.append(report)
                if key=='item_handcuffs':
                    cap=m.build.hp
                    rich=copy.deepcopy(m);rich.build.stats['max_hp']=120
                    alt=actor.decide(rich);report.update(hp120_choice=name(alt),hp120_scores=alt['scores'])
                    assert m.build.hp==38
            if num==45 and w==16:assert m.build.hp==38
        print('match',num,checks)
    assert checks['shops']==286 and len(reports)==2
    # Raw shop logs do not contain inventory popups. Test the intent and confirmation contracts separately.
    q=copy.deepcopy(state);q['build']['weapons']=[{'id':'weapon_smg_1'}]*2
    path='/root/Shop/Content/Main/WeaponsContainer/Grid/Elements/'
    q['ui']['inventory']=[dict(path=path+x,item='weapon_smg_1',button=True,enabled=True) for x in ('InventoryElement','@InventoryElement@2')]
    m=screen(q,0,0,observed_cap=cap);decision=actor.decide(m)
    for i,button in [(10,'CombineButton'),(16,'RecycleButton')]:
        assert i in decision['scores']
        intent=dict(role=role(m,i),button=m.buttons[i]);popup=copy.deepcopy(q)
        control=dict(path=DIALOG+button,item='weapon_smg_1',button=True,enabled=True)
        popup['ui']['inventory'].append(control)
        assert confirm_inventory(intent,q,popup)==control
        control['item']='weapon_smg_2';assert confirm_inventory(intent,q,popup) is None
        control['item']='weapon_smg_1';popup['counters']['materials']+=1
        assert confirm_inventory(intent,q,popup) is None
    result=dict(checks=checks,special=reports,median_ms=statistics.median(latency),synthetic_inventory_checks=6)
    print(result);r.save(D/'adapter-results.json',result)

if __name__=='__main__':test()
