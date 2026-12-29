"""One capture owned by one isolated game. Never scan for files to delete."""
from contextlib import contextmanager
import json, os, re, shutil, subprocess as sp, time
from pathlib import Path

HOME = Path.home()
ARCHIVE = HOME / "Videos/Brotato"
FEED = HOME / ".local/share/brotato-cast/feed.py"

def read(path):
    return json.loads(path.read_text())

def roster(runs, labels):
    for p in sorted(runs.glob("*/match-*/options.json"),reverse=True):
        try:
            allowed = read(p)["CharacterSelection"]["options"]
        except (ValueError, KeyError, OSError):
            continue
        chars = list(dict.fromkeys(c for c in allowed if c in labels and re.fullmatch("character_[a-z_0-9]+", c)))
        if chars:
            return chars
    raise RuntimeError("No confirmed character list")

def already_saved(character):
    return any((ARCHIVE/character).glob("D5-*.mkv"))

def finish(match, character, result, clean):
    file = match / 'capture.partial.mkv'
    if not file.is_file():
        raise RuntimeError("Capture file missing")
    state = read(match/'status.json')
    if state["outcome"] == result and result in ("death","stop","budget","interrupted"):
        file.unlink()
        print('Discarded incomplete or lost game', character, result, flush=True)
        return
    if not clean or result != 'victory' or state['outcome']!='victory' or state['wave']!=20:
        raise RuntimeError("Unverified result, capture quarantined")
    choices=[c['selection'] for c in read(match/'opening.json')['choices']]
    waves = [json.loads(l)['wave'] for l in (match/'waves.jsonl').read_text().splitlines()]
    if (choices[:2]!=['start',character] or choices[-1]!='difficulty_5'
        or read(match/'native-result.json')['last_marker']!='is_run_won'
        or sorted(set(waves))!=list(range(1,21))):
        raise RuntimeError('Missing opening, waves or native win')
    info = json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',file]))
    v,a=info['streams']
    seconds=float(info['format']['duration'])
    if ((v['width'],v['height'],v['r_frame_rate'],a['codec_name'])!=(1920,1080,'60/1','aac')
        or seconds < float(state['elapsed']) or float(v['start_time'])>0.5):
        raise RuntimeError('Incomplete video or incorrect format')
    target=ARCHIVE/character
    target.mkdir(mode=0o700,parents=True,exist_ok=True)
    final=target/('D5-'+match.parent.name+'-'+match.name+'.mkv')
    os.link(file,final)
    file.unlink()
    print("Archived",final,seconds,flush=True)

@contextmanager
def record(match, character, run):
    if shutil.disk_usage(match).free < 11*10**9:
        raise RuntimeError('Keep disk headroom for this run')
    proc=sp.Popen(['/usr/bin/python3',str(FEED),'--match',str(match)])
    result=[]
    try:
        deadline=time.monotonic()+25
        while not (match/'capturing').exists():
            if proc.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError("Cannot verify pre-game capture")
            time.sleep(.1)
        yield (result,proc)
        if result[0] in ('victory','death'):
            time.sleep(3)
            log=run.with_name('log.txt')
            if log.exists():
                markers=re.findall(rb'is_run_(?:won|lost)',log.read_bytes())
                if markers:
                    (match/'native-result.json').write_text(json.dumps({'last_marker':markers[-1].decode()}))
    finally:
        (match/'finish').touch()
        try: code=proc.wait(timeout=15)
        except sp.TimeoutExpired:
            proc.kill()
            code=proc.wait()
        if result: finish(match,character,result[0],code==0)
        if code: raise RuntimeError('Capture stopped unexpectedly')
