"""Run one requested fixed-model demonstration if Bull cleared during the switch."""
import argparse
import json
import os
import subprocess
import time

from tools.launch.bull_five import between_matches, checked
from tools.launch.fresh_round import RUNS, TRAINER, active, check_result, play
from tools.launch.reward_review import summarize


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent')
    parser.add_argument('--live-start',required=True)
    args = parser.parse_args()
    parent = RUNS/args.parent
    if (parent.parent!=RUNS or not checked(parent) or active(TRAINER)
            or active('brotato-finish-marathon') or (parent/'arena-progress.json').exists()):
        raise SystemExit('The previous scheduler or another game owns this handoff')
    game = check_result(parent)
    if (game['character']!='character_bull' or game['danger']!=5 or
            game['result']!='victory' or game['wave']!=20 or
            'character_bull' not in game['five_star'] or game['origin']!='20261227-160231-hm6esno1' or
            json.loads((parent/'config.json').read_text()).get('inference_only')):
        raise ValueError('Expected the verified pre-switch Bull victory')
    if not (active('brotato-results') and active('brotato-obs-relay')):
        raise SystemExit('Existing intermission is unavailable')
    between_matches(parent)
    if not checked(parent) or active(TRAINER):
        return
    spec=json.loads((RUNS/'bull-arena-once.json').read_text())
    if spec['parent']!=parent.name or spec['mode']!='arena_only':
        raise ValueError('Missing frozen selection')
    subprocess.run(['systemctl','--user','stop','brotato-results'],check=True)
    session=play(parent,'character_bull',5,args.live_start)
    while active(TRAINER):
        time.sleep(3)
    if not checked(session):
        return
    final=check_result(session)
    status,n,changes,peak,*_=summarize(session)
    if (final['updates'] or not status.get('frozen') or 'character_bull' not in final['five_star']
            or status['inference_only']!=n):
        raise RuntimeError('Frozen exhibition verification failed')
    with (RUNS/'viewer-feedback.md').open('a') as log:
        log.write(f"\n**trainer** · {time.strftime('%H:%M')} 公牛固定模型实战到第{status['wave']}波。"
                  f"共{n}步推理，实战更新0次，动作改动{changes}次，滚动百步最多{peak}次。"
                  f"危险5已核验{len(final['five_star'])}/50。\n")


if __name__=='__main__':
    main()
