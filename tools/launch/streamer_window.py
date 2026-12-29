"""Feed real intermission results to the existing viewer screen."""
from pathlib import Path
import json, os, sys, time, traceback
from v4.practice.runtime import atomic_json
from v4.live_storage import require_arena_space


def follow_wave20(session,progress):
    """Use the direct fit tied to this match as its entire intermission."""
    dest=session/'arena-progress.json'
    state=dict(mode='wave20_only',character='character_streamer',phase='prepare',
               episodes=0,progress=0.,elapsed=0.,seconds_budget=3600,waves='20')
    while True:
        if (session.parent/'stop.request').exists():
            return
        try:
            current=json.loads(progress.read_bytes())
            if (current['mode']!='wave20_only' or current['training_waves']!=[20]
                    or current['tested']!=0 or current['character']!='character_streamer'):
                raise ValueError('Invalid final-wave training report')
            # Do not copy weights, paths, or checkpoint metadata to the card.
            state={k:v for k,v in current.items() if k not in ('theta','best_theta','checkpoint')}
            if state['phase'] in ('fit','prepare') and time.time()-progress.stat().st_mtime>90:
                state['phase']='fallback'
        except (OSError,KeyError,ValueError):
            traceback.print_exc()
            state['phase']='fallback'
        atomic_json(dest,state)
        if state['phase'] not in ('prepare','fit'):
            print('Wave 20 only',state['phase'],state['episodes'],'offline starts',flush=True)
            time.sleep(7)
            return
        time.sleep(1)


def main(name):
    t=time.monotonic()
    os.umask(0o077)
    session=Path('models/live-linux')/name
    report=session/'arena-progress.json'
    out=Path('models/arena/streamer')/name
    game=json.loads((session/'verified-game.json').read_bytes())
    if game['character']!='character_streamer' or game['result']!='death' or game['danger']!=5:
        raise ValueError('Expected a completed loss')
    boss=out/'wave20'/'progress.json'
    if boss.is_file():
        # Scoped to this session. No shop fit, all-wave comparison, or
        # campaign replay, even if the direct fit ended before this loss.
        follow_wave20(session,boss)
        return
    require_arena_space(out)
    # A stopped numerical pass may already have recorded profiles. Keep the
    # original evidence and shop files intact when resuming this intermission.
    if (out/'fit-00').exists():
        out=out/f'refit-{time.time_ns()}'
    out.mkdir(parents=True,exist_ok=True)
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
