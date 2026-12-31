"""Verify Loud-Attack and record a completed native match."""
from marathon import *
import sys,hashlib
TRIAL=ROOT/'trial-marathon'
sys.path[:0]=[str(TRIAL),str(TRIAL/'src')]
from v4.rounded_verify import verify
def commit(m):
    state=read(FILE)
    save,=PROFILE.glob('765*/save_v3_0.json')
    check_slot(save)
    require(m==TRIAL/('match-%03d'%(native_count(state)+1)),'Out of order')
    cfg=read(m/'settings.json')
    require(save.with_name('log.txt').read_bytes().startswith((m/'native.log').read_bytes()),'Native log mismatch')
    for name,h in cfg['code'].items():
        require(hashlib.sha256((m/'source'/Path(name).name).read_bytes()).hexdigest()==h,'Source mismatch '+name)
    require(cfg['character']=='character_loud' and cfg['controller']=='flint_joint_strike' and cfg['weapon']=='weapon_ghost_flint_1' and cfg['shop_controller']=='loud_flint_shop' and cfg['weights']==read(TRIAL/'flint047/pins.json'),'Wrong Loud controller')
    result=verify(m)
    require(result['danger']==5 and all(all(w.startswith('weapon_ghost_flint_') for w in b['weapons']) for b in (read(m/'builds.json').values() if (m/'builds.json').exists() else [])),'Unexpected equipment')
    counts=read(m/'joint_strike.json')
    require(result['policy_steps']=={'joint_strike':counts['movement']} and counts['movement']>0,'Movement calls')
    require(counts['mpc_calls']==0 and not counts['fallback'] and counts['checkpoint']==cfg['weights']['joint.pt'],'Model mismatch')
    require(counts['actual_calls'].get('shop',0)==counts['shop'] and all(counts['actual_calls'][k]==counts['movement'] for k in ('forecast','movement','refiner')),'Neural call counts')
    rows=[json.loads(x) for x in (m/'flint-shop.jsonl').read_bytes().splitlines()] if (m/'flint-shop.jsonl').exists() else []
    require(len(rows)==counts['shop'] and all(r['selected'] in r['legal'] for r in rows),'Shop calls')
    require([g['id'] for g in read(m/'opening.json')['difficulty_build']['weapons']]==['weapon_ghost_flint_1'],'Expected Ghost Flint')
    end=(m/'native.log').read_bytes().rsplit(b'--Run Data end--',1)[-1]
    require((b'is_run_won' if result['victory'] else b'is_run_lost') in end,'Missing native marker')
    (m/'verified.json').write_text(json.dumps(result,indent=2))
    record(state,m,save)
    event=dict(time=datetime.datetime.now().astimezone().isoformat(),match_id=m.relative_to(ROOT).as_posix(),role='Live Operator',source='live',model_version=cfg['weights'],event='Native match verified',evidence=dict(wave=result['wave'],victory=result['victory'],partial=result.get('partial_trial',False),calls=counts),next_action='One-shot test finished, no retry.')
    temp=FILE.with_suffix('.pending')
    temp.write_text(json.dumps(state,indent=2))
    os.replace(temp,FILE)
    with (FILE.parent.parent/'events.jsonl').open('a') as f: print(json.dumps(event),file=f)
    print(m.name,event['evidence'],flush=True)
    return result
if __name__=='__main__':commit(TRIAL/sys.argv[1])
