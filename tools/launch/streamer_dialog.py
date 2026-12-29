"""Read only an active, centered LiveHime confirmation on the private display."""
from collections import defaultdict
import os
from pathlib import Path
import re
import subprocess as sp

from tools.launch.hime_window import display_env, main_window

ACCEPT={'确定','确认','关播','下播','结束直播','关闭直播','确认关播','确定关播','确认下播','确定下播','确认结束'}
CANCEL={'取消','继续直播','继续开播','再播一会','再播一会儿','暂不关播','暂不下播'}
END=re.compile('结束(?:本次|当前)?直播|关闭(?:本次|当前)?直播|关播|下播|停止直播')


def focused(env):
    """Check the window owner, geometry and active focus. Ignore the main preview."""
    active=sp.check_output(['xprop','-root','_NET_ACTIVE_WINDOW'],env=env,text=True,timeout=3).split()[-1]
    tree=sp.check_output(['xwininfo','-root','-tree'],env=env,text=True,timeout=3)
    if not re.fullmatch('0x[0-9a-f]+',active) or int(active,16)==main_window(tree):
        return None
    win=re.search(r'^\s*'+active+r' .*?: \("livehime\.exe" "livehime\.exe"\)\s+'
                  r'(\d+)x(\d+)\+\d+\+\d+\s+\+(\d+)\+(\d+)',tree,re.M)
    if not win:
        return None
    w,h,x,y=map(int,win.groups())
    if 260<=w<=700 and 115<=h<=540 and abs(x+w/2-960)<=55 and abs(y+h/2-540)<=55:
        return active,w,h,x,y
    return None


def phrases(tsv,scale):
    """Keep individual adjacent buttons separate even on a single OCR line."""
    lines=defaultdict(list)
    for row in tsv.splitlines():
        cells=row.split('\t',11)
        if len(cells)!=12 or cells[0]!='5' or not cells[-1].strip():
            continue
        x,y,w,h=[round(int(v)/scale) for v in cells[6:10]]
        lines[tuple(cells[1:5])].append((x,y,x+w,y+h,cells[-1].strip()))
    for line in lines.values():
        group=[]
        for word in sorted(line):
            if group and word[0]-group[-1][2]>15:
                yield bounds(group)
                group=[]
            group.append(word)
        if group:
            yield bounds(group)


def bounds(group):
    left,top,right,bottom,text=zip(*group)
    return ''.join(text),(min(left)+max(right))//2,(min(top)+max(bottom))//2


def target(words,w,h):
    """Require the end question above one unique affirmative and one dismissal."""
    labels=[(label,x,y) for label,x,y in words if .45*h<y<.95*h and .08*w<x<.92*w]
    yes=[(x,y) for label,x,y in labels if label in ACCEPT]
    no=[(x,y) for label,x,y in labels if label in CANCEL]
    if len(yes)!=1 or len(no)!=1:
        return None
    (x,y),(other,row)=yes[0],no[0]
    if abs(row-y)>8 or abs(other-x)<55:
        return None
    prompt=''.join(label for label,_,cy in words if cy<min(row,y)-12)
    if (END.search(prompt) and not any(s in prompt for s in (
            '取消','预约','重开','重新开播','自动关播','定时','断线','验证','退出','保存','删除','分享','举报','切换'))):
        return x,y
    return None


def locate(png,root,scale):
    """Use the locally unpacked Chinese reader. No image leaves the display host."""
    import cv2
    import numpy as np
    img=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_COLOR)[:,:,2]
    h,w=img.shape
    # Separate the bright text of a colored button from the darker text
    # of its neighbor before asking the reader for one line of labels.
    ink=255-cv2.absdiff(img,cv2.medianBlur(img,13))
    img=cv2.resize(ink,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    usr=Path(root)/'ocr/usr'
    env=dict(os.environ,LD_LIBRARY_PATH=str(usr/'lib/x86_64-linux-gnu'),
             TESSDATA_PREFIX=str(usr/'share/tesseract-ocr/5/tessdata'),OMP_THREAD_LIMIT='1')
    tsv=sp.check_output([str(usr/'bin/tesseract'),'stdin','stdout','-l','chi_sim','--psm','6',
                         '-c','tessedit_create_tsv=1'],input=cv2.imencode('.png',img)[1].tobytes(),
                        env=env,timeout=6,stderr=sp.DEVNULL).decode()
    return target(list(phrases(tsv,scale)),w,h)


def read_button(root,scale):
    env=display_env()
    dialog=focused(env)
    if dialog is None:
        return None
    _,w,h,x,y=dialog
    buf=sp.check_output(['ffmpeg','-nostdin','-v','error','-f','x11grab','-video_size',f'{w}x{h}',
                         '-i',f':43+{x},{y}','-frames:v','1','-f','image2pipe','-vcodec','png','-'],
                        env=env,timeout=7)
    point=locate(buf,root,scale)
    if point and focused(env)==dialog:
        return dialog,x+point[0],y+point[1]


def matching(first,second):
    return bool(first and second and first[0]==second[0] and
                abs(first[1]-second[1])<=3 and abs(first[2]-second[2])<=3)
