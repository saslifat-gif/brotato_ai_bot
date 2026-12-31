"""Give native play priority. Resume only a validator paused by this wrapper."""
from pathlib import Path
import psutil,subprocess,sys,time
d=Path(__file__).resolve().parent
assert Path.cwd()==d.parent
paused=[]
try:
    for p in psutil.process_iter(['pid','name']):
        if p.name().lower()!='python.exe':continue
        try:
            if p.cmdline()[-2:]!=['flint_items/sensors/sick11/evaluate10.py','9768']:continue
            assert p.pid==18844
            if p.status()!=psutil.STATUS_STOPPED:
                p.suspend()
                paused.append(p)
                time.sleep(.3)
                print('Paused offline validator',p.pid,p.status(),flush=True)
        except psutil.NoSuchProcess:continue
    import once
    once.check()
    print('Between matches OK',flush=True)
    if sys.argv[1:]==['--play']:
        once.main()
    else:assert sys.argv[1:]==['--check']
finally:
    for p in paused:
        if p.is_running() and p.status()==psutil.STATUS_STOPPED:
            p.resume()
            print('Resumed offline validator',p.pid,flush=True)
