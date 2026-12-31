"""Provenance for an additional MPC-free run with motion and collision corrections."""
from motion_model import *
import volume_train as prior
from volume_train import MEM,support,torch,GOAL,EPOCHS,RATES,GROUPS,HISTORY,groups,upload,cpu_state,run_batch,optimize
TRAIN,VAL,TEST,SUPPORT=90110001,90210001,90310001,90410001
RUN=ROOT/'runs/flint-strike1-90110001'
VALID=ROOT/'runs/flint-strike-check-90210001'
CAL=ROOT/'runs/flint-strike-support-90410001'
SOURCE=prior.RUN
assert api.attack_tests()==0
def parent():
    history=sw.read(SOURCE/'training.json')
    last=history[-1]
    assert last['steps']>=GOAL and history[-2]['steps']<GOAL
    assert last['steps']==sum(x['metrics']['policy_calls'] for x in history)
    assert all(not x['mpc'] and not x['fallback'] and not x['metrics']['mpc_calls'] for x in history)
    assert max(max(x['seeds']) for x in history)<TRAIN
    ck=SOURCE/last['checkpoint']
    assert sw.read(ck/'checkpoint.json')==last and last['hash']==digest(ck/'joint.pt')
    return ck,last
def motion_totals(rows):
    q={k:sum(w[k] for x in rows for w in x['waves']) for k in ('motion_spawns','charges','speed_boosts','pursuit_resets','enemy_bullets','slashes','pillars')}
    assert q['motion_spawns']>0
    return q
