"""Follow the last profile handoff and play only the remaining Streamer clear."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time

from tools.launch.fresh_round import RUNS, BASE, TRAINER, active, check_result, play
from tools.launch.reward_review import summarize
from v4.live_storage import require_space
from v4.practice.runtime import atomic_json, digest

ARENA = BASE/'models/arena/streamer'
CHAR = 'character_streamer'
ORIGIN = '20261227-160231-hm6esno1'
START = '2026-12-28T04:25:53'


def read(path):
    return json.loads(path.read_bytes())


def stop():
    if (RUNS/'stop.request').exists():
        raise SystemExit('Stop requested')


def verify(session):
    stop()
    if any((RUNS/k).read_text().strip()!=session.name for k in ('current','verified')):
        raise RuntimeError('Profile changed or unverified')
    result=check_result(session)
    if result['origin']!=ORIGIN or result['danger']!=5 or result['total']!=50:
        raise ValueError('Unexpected roster or difficulty')
    if len(set(result['five_star'])-{CHAR})!=49:
        raise ValueError('Expected 49 other clears')
    return result


def seed():
    # Last Slingshot checkpoint to reach wave 7 under the current movement cap.
    old=RUNS/'20261228-210056-rv6owwxw'
    cfg=read(old/'verified-game.json')
    if (cfg['origin']!=ORIGIN or cfg['character']!=CHAR or cfg['danger']!=5
            or not read(old/'integrity.json')['reload']):
        raise ValueError('Unexpected Streamer baseline')
    dest=ARENA/'baseline.zip'
    checkpoint=old/'policy_final.zip'
    if not dest.exists():
        shutil.copyfile(checkpoint,dest)
    if digest(checkpoint)!=digest(dest):
        raise ValueError('Streamer baseline mismatch')
    return dict(path=str(dest.relative_to(BASE)),sha256=digest(dest),weights=read(old/'integrity.json')['final'])


def choose(session):
    model=read(ARENA/'play.json') if (ARENA/'play.json').is_file() else seed()
    path=(BASE/model['path']).resolve(strict=True)
    if not path.is_relative_to(ARENA) or digest(path)!=model['sha256']:
        raise ValueError('Unverified specialist')
    atomic_json(RUNS/'streamer-arena-once.json',dict(mode='arena_only',parent=session.name,
        checkpoint=model['path'],sha256=model['sha256'],reward_parameters=model.get('reward_parameters')))
    print('Next Streamer checkpoint',model['path'],flush=True)


def finished(session, result, *, announce=True):
    if result['character']!=CHAR or result['updates']!=0:
        raise ValueError('Expected frozen Streamer')
    s,n,k,peak,idle,*_=summarize(session)
    if not s.get('frozen') or s['inference_only']!=n:
        raise ValueError('Frozen action mismatch')
    if not all(w['physics_hz']==60 and w['time_scale']==1 for w in
               map(json.loads,(session/'match-001/waves.jsonl').read_text().splitlines())):
        raise ValueError('Unexpected clock')
    won=result['result']=='victory'
    if won!=(CHAR in result['five_star']) or (won and result['wave']!=20):
        raise ValueError('Inconsistent final save')
    if not announce:
        return won
    with (RUNS/'viewer-feedback.md').open('a') as f:
        label='通关' if won else '阵亡'
        f.write(f"\n**trainer** · {time.strftime('%H:%M')} 网络主播第{s['wave']}波{label}。"
                f"原存档危险5核验{len(result['five_star'])}/50。固定模型推理{n}次，实战更新0次，"
                f"动作改动{k}次（{k/n:.2%}），滚动百步最多{peak}次，主动停{idle}次。\n")
    return won


def restart_parent(session):
    """Start afresh after the requested interruption, retaining the stopped run for audit."""
    from v4.fresh_progress import five_star, history, verify_game
    status=read(session/'session.json')
    chain=list(history(session))
    current,cfg,integrity=chain[0]
    parent=chain[1][0]
    marker=RUNS/'stop.request'
    handoff=ARENA/session.name
    if (session.name!='20261229-000921-fh2lbzgp' or status['state']!='stop' or
            active(TRAINER) or not marker.is_file() or current!=session or
            any((RUNS/k).read_text().strip()!=session.name for k in ('current','verified'))
            or chain[-1][0].name!=ORIGIN or cfg['character']!=CHAR or cfg['danger']!=5):
        raise RuntimeError('Unexpected interruption')
    result=verify_game(parent)
    if (result['character']!=CHAR or result['result']!='death' or
            len(five_star(parent))!=49 or CHAR in five_star(parent)
            or five_star(parent)!=five_star(session)):
        raise RuntimeError('Unexpected profile change')
    s,n,*_=summarize(session)
    trial=integrity['arena_trial']
    if (not s['frozen'] or s['inference_only']!=n or integrity['updates'] or
            trial['initial']!=trial['final'] or not trial['reload'] or
            digest(session/'arena_final.zip')!=trial['sha256'] or
            digest(session/'shop-frozen.json')!=trial['shop']['sha256'] or
            read(handoff/'comparison.json')['chosen']!=read(ARENA/'play.json') or
            read(session/'arena-progress.json')['phase']!='ready'):
        raise RuntimeError('Unverified policies')
    atomic_json(session/'handoff.json',dict(restart_from=parent.name,reason='Requested complete restart',
        inference_only=n,updates=0,five_star=49,arena=str(handoff.relative_to(BASE))))
    # Keep the complete progress card available to the following game's overlay.
    atomic_json(parent/'arena-progress.json',read(session/'arena-progress.json'))
    for key in ('current','verified'):
        tmp=RUNS/(key+'.restart')
        tmp.write_text(parent.name)
        tmp.replace(RUNS/key)
    marker.replace(handoff/'stop.acknowledged')
    print('Restarting from completed game',parent.name,flush=True)
    return parent


def run():
    os.umask(0o077)
    ARENA.mkdir(exist_ok=True,parents=True)
    if not (ARENA/'best.json').exists():
        atomic_json(ARENA/'best.json',seed())
    session=RUNS/(RUNS/'current').read_text().strip()
    restarting=sys.argv[1:]==['--restart-trained']
    resuming=sys.argv[1:]==['--resume-window']
    once=sys.argv[1:2]==['--large-once-after']
    if once:
        if sys.argv[2:]!=[session.name] or active(TRAINER):
            raise RuntimeError('Expected an idle verified parent for one Large game')
        request=read(RUNS/'streamer-large-once.json')
        trial=read(session/'config.json')['arena_trial']
        movement=trial['movement']
        if (request['parent']!=session.name or request['predictor']!=movement['sha256']
                or request['head']!=movement['head'] or request['commit']!=movement['commit']
                or read(ARENA/'shop-active.json')['sha256']!=trial['shop']['sha256']
                or read(ARENA/'play.json')['sha256']!=trial['sha256']):
            raise ValueError('Expected the same Large predictor, movement head and frozen shop')
        parent=session
    elif sys.argv[1:] and not (restarting or resuming):
        raise SystemExit('Unknown Streamer launch mode')
    if resuming and (active(TRAINER) or read(session/'verified-game.json')['result']!='death'
                     or not (ARENA/session.name/'fit-00').is_dir()):
        raise RuntimeError('Expected a stopped offline intermission')
    if restarting:
        deadline=time.monotonic()+150
        while read(session/'arena-progress.json')['phase']!='ready':
            if time.monotonic()>deadline:
                raise TimeoutError('Training window did not finish')
            time.sleep(1)
        time.sleep(6)
        session=restart_parent(session)
    print('Watching',session.name,flush=True)
    while True:
        while active(TRAINER) or active('brotato-arena-exhibition'):
            stop()
            time.sleep(2)
        result=verify(session)
        if once and session==parent:
            if result['character']!=CHAR or result['result']!='death':
                raise ValueError('Expected a verified Streamer loss')
        elif restarting:
            restarting=False
        elif result['character']==CHAR:
            if finished(session,result,announce=not resuming):
                atomic_json(ARENA/'verified-clear.json',result)
                print('Verified final victory',session.name,flush=True)
                if (BASE/'tools/launch/streamer_end.py').is_file():
                    subprocess.run([sys.executable,'-u','-m','tools.launch.streamer_end',session.name],
                                   cwd=BASE,check=True)
                break
            if once:
                print('Large game finished. No intermission training or restart.',flush=True)
                return
            resuming=False
            subprocess.run([sys.executable,'-u','-m','tools.launch.streamer_window',session.name],
                           cwd=BASE,check=True)
        elif session.name not in ('20261228-235756-sppyehao','20261228-233351-o5phufdt') or CHAR in result['five_star']:
            raise ValueError('Unexpected handoff')
        stop()
        if active(TRAINER) or (RUNS/'current').read_text().strip()!=session.name:
            raise RuntimeError('Changed match')
        require_space(RUNS.parent)
        choose(session)
        if active('brotato-results'):
            subprocess.run(['systemctl','--user','stop','brotato-results'],check=True)
        try:
            session=play(session,CHAR,5,START)
        except (TimeoutError,subprocess.TimeoutExpired):
            current=RUNS/(RUNS/'current').read_text().strip()
            cfg=read(current/'config.json')
            if (cfg.get('continued_from')!=session.name or cfg['character']!=CHAR or
                not cfg.get('inference_only') or not (current/'match-001/status.json').exists()):
                raise
            session=current


if __name__=='__main__':
    run()
