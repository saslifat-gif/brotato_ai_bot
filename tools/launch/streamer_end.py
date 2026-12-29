"""Guard the native End Live control for the one requested Streamer broadcast."""
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
import urllib.request

from tools.launch.hime_window import change_window, display_env, main_window
from tools.launch.streamer_final import ARENA, CHAR, ORIGIN, RUNS, START, TRAINER, active, read
from v4.fresh_progress import verify_game
from v4.practice.runtime import atomic_json, digest

ROOM=12779462
UI=Path.home()/'.local/share/brotato-livehime/capture/ui43.py'


def room():
    url=f'https://api.live.bilibili.com/room/v1/Room/get_info?room_id={ROOM}'
    headers={'Referer':f'https://live.bilibili.com/{ROOM}','User-Agent':'Mozilla/5.0'}
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=8) as resp:
        row=json.load(resp)
    if row['code'] or row['data']['room_id']!=ROOM:
        raise ValueError('Room identity mismatch')
    return {k:row['data'][k] for k in ('live_time','live_status','room_id')}


def same_stream(row):
    return (row['room_id']==ROOM and row['live_status']==1
            and row['live_time'].replace(' ','T')==START)


def cleared(row,name):
    return (row['session']==name and row['origin']==ORIGIN and row['character']==CHAR
            and row['danger']==5 and row['wave']==20 and row['result']=='victory'
            and row['updates']==0 and CHAR in row['five_star']
            and len(set(row['five_star']))==row['total']==50)


def verify(name):
    if (Path(name).name!=name or name.startswith('.') or active(TRAINER)
            or any((RUNS/k).read_text().strip()!=name for k in ('current','verified'))):
        raise ValueError('No final handoff')
    session=RUNS/name
    result=read(ARENA/'verified-clear.json')
    if not cleared(result,name) or result!=verify_game(session):
        raise ValueError('No verified Streamer victory')
    cfg=read(session/'config.json')
    if not cfg['inference_only'] or digest(session/'shop-frozen.json')!=cfg['arena_trial']['shop']['sha256']:
        raise ValueError('Unverified policy')
    return result


def end_control():
    import cv2
    import numpy as np
    env=display_env()
    tree=sp.check_output(['xwininfo','-root','-tree'],text=True,env=env)
    wid=main_window(tree)
    if not re.search(r'^\s*'+hex(wid)+r' .*1644x941\+0\+0\s+\+138\+69',tree,re.M):
        raise RuntimeError('Publisher position changed')
    sp.run([sys.executable,str(UI),'m1185,789','wait=0.5','m1398,940','wait=2.6'],env=env,check=True)
    buf=sp.check_output(['ffmpeg','-nostdin','-v','error','-f','x11grab','-video_size','206x122',
        '-i',':43+1246,851','-frames:v','1','-f','image2pipe','-vcodec','png','-'],
        env=env,timeout=7)
    snap=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    template=cv2.imread(str(ARENA/'end-hover.png'))
    # Match both the power icon and the 关播 label. Exclude the changing timer.
    diff=cv2.absdiff(snap,template)[73:105,166:206]
    if diff.mean()>3 or (diff>50).mean()>.02:
        raise ValueError('Cannot confirm End Live button')
    return round(float(diff.mean()),3)


def confirm_dialog(name):
    """Allow a single, verified confirmation of the pending native request."""
    from tools.launch.streamer_dialog import read_button, matching, focused
    entry=read(ARENA/'end-request.json')
    if entry['session']!=name or not 0<=time.time()-entry['requested']<60:
        return False
    candidate=read_button(ARENA,3)
    if not candidate:
        return False
    verify(name)
    if not same_stream(room()):
        return False
    repeat=read_button(ARENA,4)
    if not matching(candidate,repeat) or focused(display_env())!=candidate[0]:
        return False
    if active(TRAINER) or (RUNS/'current').read_text().strip()!=name:
        return False
    with (ARENA/'end-confirmation.json').open('x') as f:
        json.dump(dict(session=name,requested=time.time()),f)
    sp.run([sys.executable,str(UI),f'{repeat[1]},{repeat[2]}'],check=True)
    print('Confirmed End Live on the private display.',flush=True)
    return True


def request_end(name):
    verify(name)
    if not same_stream(room()):
        raise ValueError('Original stream is no longer active')
    change_window(False)
    if not same_stream(room()):
        raise ValueError('Room changed')
    for attempt in range(3):
        try:
            diff=end_control()
            break
        except ValueError:
            if attempt==2:
                raise
    if active(TRAINER) or (RUNS/'current').read_text().strip()!=name:
        raise RuntimeError('A new match began')
    with (ARENA/'end-request.json').open('x') as f:
        json.dump(dict(session=name,requested=time.time(),diff=diff),f)
    sp.run([sys.executable,str(UI),'1398,940'],check=True)
    print('End Live requested. Verify the native dialog and public status.',flush=True)
    confirmed=False
    for poll in range(12):
        time.sleep(2)
        try:
            status=room()
        except (OSError,ValueError):
            continue
        if status['live_status']==0:
            atomic_json(ARENA/'ended.json',dict(session=name,verified=time.time(),**status))
            print('Public room offline',flush=True)
            return
        if not same_stream(status):
            break
        if not confirmed and poll in (0,2,4):
            try:
                confirmed=confirm_dialog(name)
            except (OSError,ValueError,RuntimeError,sp.SubprocessError) as exc:
                print('No verified confirmation',type(exc).__name__,flush=True)
    raise RuntimeError('Check the native confirmation on the private display')


if __name__=='__main__':
    os.umask(0o077)
    request_end(sys.argv[1])
