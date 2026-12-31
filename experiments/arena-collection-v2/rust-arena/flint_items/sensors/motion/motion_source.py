"""Provenance for an additional MPC-free run with motion and collision corrections."""
from motion_model import *
import volume_train as prior
from volume_train import MEM,support,torch,GOAL,EPOCHS,RATES,GROUPS,HISTORY,groups,upload,cpu_state,run_batch,optimize
TRAIN,VAL,TEST,SUPPORT=89410001,89510001,89610001,89710001
RUN=ROOT/'runs/flint-motion10-89410001'
VALID=ROOT/'runs/flint-motion-validation-89510001'
CAL=ROOT/'runs/flint-motion-support-89710001'
SOURCE=prior.RUN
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
    q={k:sum(w[k] for x in rows for w in x['waves']) for k in ('motion_spawns','charges','speed_boosts','pursuit_resets')}
    assert q['motion_spawns']>0
    return q
