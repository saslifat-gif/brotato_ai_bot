import time,os,socket,json,threading,sys,traceback,collections
from pathlib import Path
from capture import key,stats
D=Path(__file__).resolve().parent
os.chdir(D)
sys.stdout=sys.stderr=open('record.log','a',encoding='utf8',buffering=1)
base=D.parent
run=next((Path(os.environ['APPDATA'])/'Brotato').glob('765*/run_v3_2.json'))
clock=time.time
start=clock()
finish=threading.Event()
def line(f,r):
 f.write(json.dumps(r,separators=(',',':'))+'\n')
def saves():
 seen=set()
 with open('saves.jsonl','a',buffering=1) as f:
  while not finish.is_set():
   for p in run.parent.glob('run_v3_2*'):
    try:
     stamp=p.stat().st_mtime
     if stamp in seen or stamp<start-2:continue
     data=json.loads(p.read_text(encoding='utf8'))['current_run_state']
     seen.add(stamp)
     if not data.get('has_run_state'):continue
     pl=data['players_data'][0];eff=pl['effects']
     fields=stats+['stat_armor','stat_max_hp','stat_speed','stat_range','stat_dodge','stat_lifesteal','stat_hp_regeneration','stat_harvesting','stat_luck','stat_melee_damage','stat_elemental_damage','stat_engineering']
     line(f,dict(time=stamp,w=data['current_wave'],cash=pl['gold'],stats=[eff.get(key(k)) for k in stats],
        all_stats={k:eff.get(key(k)) for k in fields},level=pl['current_level'],hp=pl['current_health'],
        character=pl['current_character'],difficulty=data['current_difficulty'],endless=data.get('is_endless_run'),
        weapons=sorted(x['my_id'] for x in pl['weapons']),items=sorted(x['my_id'] for x in pl['items']),
        weapon_damage=[[x['my_id'],x.get('dmg_dealt_last_wave')] for x in pl['weapons']],
        offers=sorted(x[0]['my_id'] for x in data['shop_items'][0] if x),paid=data['paid_reroll_count'][0],
        free=data['free_rerolls'][0],reduction=eff.get(key('reroll_price_reduction'),0),upgrades=pl['upgrades_taken']))
    except (ValueError,KeyError,OSError,IndexError,TypeError):pass
   finish.wait(.12)
threading.Thread(target=saves,daemon=True).start()
print('started',start)
n=0;begin=None;last=0;wave=0;phase='';lastprint=0;seen_dead=False
def report(state):
 info=dict(state=state,frames=n,begin=begin,wave=wave,phase=phase,last=clock(),last_main=last,dead=seen_dead)
 Path('progress.tmp').write_text(json.dumps(info));os.replace('progress.tmp','progress.json')
try:
 with open('frames.jsonl','a',buffering=65536) as f:
  while clock()-start<5100 and not finish.is_set():
   try:
    with socket.create_connection(('127.0.0.1',4243),timeout=12) as sock:
     for raw in sock.makefile('rb'):
      m=json.loads(raw);p=m['player'];w=m['wave'];phase=m['phase'];now=clock()
      if phase=='Main' and w>0 and p.get('max_health',0)>0:
       if w==1 and not begin:
        if begin:finish.set();break
        begin=now;print('new game',now);seen_dead=False
       if w!=wave:print('wave',w,now)
       wave=w;last=now
       if begin and p.get('health')==0:seen_dead=True
      v=p.get('position',{})
      line(f,[round(now,3),m['published_at_ms'],m['physics_frame'],phase,w,p.get('health'),p.get('max_health'),v.get('x'),v.get('y'),m['action'],len(m['enemies']),len(m['projectiles'])])
      n+=1
      if begin and (seen_dead or phase.lower()=='endrun'):
       print('endrun',now);finish.set();break
      if now-lastprint>3:
       f.flush();report('recording' if begin else 'waiting');lastprint=now
       if now-start>5100 or (D/'stop').exists():finish.set();break
   except (OSError,ValueError,KeyError) as ex:
    print(clock(),repr(ex));time.sleep(1)
 finish.set();report('finished')
except BaseException:
 traceback.print_exc();report('error')
