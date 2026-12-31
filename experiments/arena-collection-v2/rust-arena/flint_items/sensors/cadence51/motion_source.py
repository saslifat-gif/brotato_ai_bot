"""Provenance for an additional MPC-free run with motion and collision corrections."""
from motion_model import *
import volume_train as prior
from volume_train import MEM,support,torch,GOAL,EPOCHS,RATES,GROUPS,HISTORY,groups,upload,cpu_state,run_batch,optimize
TRAIN,VAL,TEST,SUPPORT=91210001,91310001,91410001,91510001
RUN=ROOT/'runs/flint-cadence10-91210001'
VALID=ROOT/'runs/flint-cadence-validation-91310001'
CAL=ROOT/'runs/flint-cadence-support-91510001'
SOURCE=ROOT/'runs/flint-strike1-resume-90610001'
assert digest(DLL)=='4fb7375800e48cce796fc1a3fbcecd128d959da6a6f83395090d1ed0bf40dd1d'
assert GOAL==10_000_000
assert api.attack_tests()==0
def parent():
    history=sw.read(SOURCE/'training.json')
    last=history[-1]
    assert last['steps']==1_021_713 and last['updates']==168 and last['goal']==1_000_000
    assert last['hash']=='4265c740b364b721049f97d0f4cffb0c3c36f880501175f90e98028bf0eb9bd3'
    assert sw.read(ROOT.parent/'trial-marathon/match-047/joint_strike.json')['checkpoint']==last['hash']
    for batch in history:
        folder=SOURCE/batch['checkpoint']
        assert sw.read(folder/'checkpoint.json')==batch and digest(folder/'joint.pt')==batch['hash']
        episodes=sw.read(folder/'episodes.json')
        assert [q['seed'] for q in episodes]==batch['seeds']
        assert sum(q['ticks'] for q in episodes)==batch['metrics']['policy_calls']
    assert last['steps']==sum(x['metrics']['policy_calls'] for x in history)
    assert all(not x['mpc'] and not x['fallback'] and not x['metrics']['mpc_calls'] for x in history)
    assert max(max(x['seeds']) for x in history)<TRAIN
    ck=SOURCE/last['checkpoint']
    assert sw.read(ck/'checkpoint.json')==last and last['hash']==digest(ck/'joint.pt')
    return ck,last
def motion_totals(rows):
    q={k:sum(w[k] for x in rows for w in x['waves']) for k in ('motion_spawns','charges','speed_boosts','pursuit_resets','enemy_bullets','slashes','pillars','material_value_spawned','children','hatched','suppressed')}
    assert q['motion_spawns']>0
    return q
