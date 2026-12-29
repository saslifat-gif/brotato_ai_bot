"""Feed real intermission results to the existing viewer screen."""
from pathlib import Path
import json, os, sys, time, traceback
from v4.practice.runtime import atomic_json
from v4.live_storage import require_arena_space

def main(name):
    t=time.monotonic()
    os.umask(0o077)
    session=Path('models/live-linux')/name
    report=session/'arena-progress.json'
    out=Path('models/arena/streamer')/name
    require_arena_space(out)
    # A stopped numerical pass may already have recorded profiles. Keep the
    # original evidence and shop files intact when resuming this intermission.
    if (out/'fit-00').exists():
        out=out/f'refit-{time.time_ns()}'
    out.mkdir(parents=True,exist_ok=True)
    game=json.loads((session/'verified-game.json').read_bytes())
    if game['character']!='character_streamer' or game['result']!='death' or game['danger']!=5:
        raise ValueError('Expected a completed loss')
    state=dict(character=game['character'],phase='prepare',waves='1 至 7',progress=0.,
               episodes=0,completed=0,profiles=6,tested=0)
    def write():
        state['elapsed']=time.monotonic()-t
        stage=state.get('linked_stage') if state['phase']=='income' else state['phase']
        if state['phase']=='income' and 'campaign_wave' in state:
            stage='campaign'
        state.setdefault('stage_start_s',{}).setdefault(stage,state['elapsed'])
        view=state.copy()
        if view['phase'] not in ('income','ready'):
            view['progress']*=.76
        if view['phase'] not in ('ready','fallback') and 'campaign_wave' not in view:
            view['progress']*=.84
        atomic_json(report,view)
    write()
    for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[var]='1'
    try:
        from tools.launch.streamer_shop import accepted,games,train
        names=games()
        shop=train(out,names)
        test=shop['validation']
        state.update(shop_trials=shop['simulations'],shop_test=test['decisions'],shop_delta=test['delta'],
                     shop_gpus=len(shop.get('compute',{}).get('devices',[])),shop_offers=shop['offers'],
                     shop_structures=test.get('structures',0),
                     shop_previous=shop.get('paired',{}).get('delta'),shop_accepted=accepted(shop))
        write()
        from tools.launch.streamer_arena import train_window
        train_window(out,names,state,write,t)
    except Exception:
        traceback.print_exc()
        state['phase']='fallback'
        write()
    time.sleep(7)

if __name__=='__main__':
    main(sys.argv[1])
