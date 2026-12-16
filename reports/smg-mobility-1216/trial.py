from pathlib import Path
import sys,time,os,json,subprocess,traceback,hashlib
d=Path(__file__).resolve().parent
root=d.parent.parent
os.chdir(root)
sys.path[:0]=[str(d),str(root),str(root/'src')]
sys.stdout=sys.stderr=open(d/'trial.log','a',encoding='utf8',buffering=1)
os.environ.update(BROTATO_V4_FULL_RESTART='1',BROTATO_V4_COMBAT_DATASET=str(d/'decisions.jsonl'),BROTATO_V4_UI_DATASET=str(d/'shop.jsonl'),BROTATO_V4_UI_BUILD_PROFILE='ranged_sustain',BROTATO_V4_AUTOMATE_MENUS='1',BROTATO_V4_SAFETY_SHIELD='1',BROTATO_V4_POLICY_MODE='HANDCRAFTED',BROTATO_V4_RESET_TIMEOUT='90',BROTATO_V4_STATE_TIMEOUT='30')
from capture import key,stats
from planner import dps,options,plans,rate
from v4.ui_automation import AutoUiController,available_actions,UiAutomationResult,ui_action_message
from v4.config import load_config
from v4.env.brotato_api_env import BrotatoApiEnv
from v4.combat_policy import HierarchicalCombatVectorizer
from brotato_ai.training.checkpoints import load_temporal_checkpoint
import torch
run=next((Path(os.environ['APPDATA'])/'Brotato').glob('765*/run_v3_2.json'))
tracked=stats+['stat_speed','stat_armor','stat_pickup_range']
def snapshot():
 try:
  data=json.loads(run.read_text(encoding='utf8'))['current_run_state']
  pl=data['players_data'][0]
  return data['current_wave'],pl['gold'],tuple(pl['effects'].get(key(k),0) for k in tracked),data['free_rerolls'][0],data['paid_reroll_count'][0]
 except Exception:return None
def delta(c):
 return tuple(sum(e.get('value',0) for e in c.get('effects',[]) if e.get('key')==k and not e.get('custom_key')) for k in tracked)
def signature(s):
 return (s['phase'],s['counters']['materials'],tuple(x.get('id') for k in ('items','weapons') for x in s.get('build',{}).get(k,[])),tuple((x['id'],(x.get('choice') or {}).get('id')) for x in s['ui']['actions'] if x['name']!='BanButton'))
class Live(AutoUiController):
 values=(0,0,0,0,5,0,0)
 def decide(self,s):
  w=s['wave']['number'];b=s['counters']['materials']
  guns=tuple(int(x['id'][-1]) for x in s.get('build',{}).get('weapons',[]) if x['id'].startswith('weapon_smg_'))
  if not guns or s['phase'] not in ('upgrade','shop'):return self.choose(s)
  snap=snapshot()
  if snap and snap[0]==w and snap[1]==b and s['phase']=='shop':self.values=snap[2]
  speed,armor,pickup=self.values[4:]
  base=dps(guns,self.values[:4])
  def eligible(c):
   v,a,_=delta(c)[4:]
   return armor+a>=min(0,armor) and speed+v>=min(speed,20) and c.get('id')!='item_shackles'
  def utility(c):
   v,a,r=delta(c)[4:]
   movement=min(20,speed+v)-min(20,speed)
   defense=min(2,armor+a)-min(2,armor)
   return .037*movement+.035*defense+.0015*r + (.05 if c.get('id') in ('item_baby_gecko','item_alien_tongue','item_bag','item_dangerous_bunny') else 0)
  if s['phase']=='upgrade':
   choices=[a for a in available_actions(s,'upgrade_choice') if eligible(a['choice'])]
   def score(a):
    c=a['choice']
    return dps(guns,tuple(x+y for x,y in zip(self.values,delta(c)))[:4])/base-1+utility(c)
   if choices and max(map(score,choices))>0:return dict(max(choices,key=score),_policy_source='mobility_upgrade')
   return self.choose(s)
  self._enter_shop(s)
  acts={}
  for a in available_actions(s,'buy'):
   c=a.get('choice') or {}
   if a['name']!='BuyButton' or not c.get('affordable') or not 0<=c.get('price',-1)<=b or not eligible(c):continue
   k=c['id']
   if k.startswith('weapon_smg_') or (k.startswith('item_') and (utility(c)>0 or max(delta(c)[:4])>0)):
    acts[k]=a
  offers=tuple((k,a['choice']['price'],*delta(a['choice'])[:4]) for k,a in acts.items())
  def value(p):
   bonus=sum(utility(acts[k]['choice']) for k in p[3])
   merges=sum(k.startswith('weapon_smg_') for k in p[3])
   return (len(p[0]),dps(p[0],p[1])/base+bonus+.085*merges-.025*(b-p[2])/max(1,b),p[2])
  plan=max(plans(guns,self.values[:4],b,offers),key=value)
  if plan[-1]:
   name=next((k for k in plan[-1] if k.startswith('weapon_')),plan[-1][0])
   return dict(acts[name],_policy_source='mobility_basket',_policy_score=value(plan)[1])
  roll=available_actions(s,'reroll')
  free,paid=(snap[3],snap[4]) if snap and snap[:2]==(w,b) else (0,self._shop_rerolls)
  fee=rate(w,paid,free=free)
  if roll and self._shop_rerolls<7 and (free or (b>=fee+max(15,3*w) and (len(guns)<6 or fee<=b*.16))):
   return dict(roll[0],_policy_source='bounded_refresh')
  return next(iter(available_actions(s,'next_wave')),None)
 def advance(self,server,state,sequence,timeout_sec,*,allow_restart=False):
  observed=[];sent=[];confirmed=[];pending=None;start=time.time();last=0;fail=0
  while state['phase']!='combat':
   if time.time()-start>75:raise TimeoutError(state['phase'])
   if state['phase'] in ('victory','game_over'):
    if not allow_restart:break
    state=dict(state,phase='game_over')
   now=time.time()
   if pending and now-last>.19:
    role,sig,a=pending
    sig2=signature(state)
    changed=sig2!=sig
    if role=='buy':changed=sig[1]>sig2[1] and sig[2]!=sig2[2]
    if role=='reroll':changed=sig[3]!=sig2[3]
    if changed:
     confirmed.append(role);pending=None;fail=0
     if role in ('upgrade_choice','take_item','buy'):
      self.values=tuple(x+y for x,y in zip(self.values,delta(a.get('choice') or {})))
     print('confirmed',role,sig[1],sig2[1])
    elif now-last>1.1:
     pending=None;fail+=1
     print('unconfirmed',role,fail)
   if not pending and now-last>.19:
    if fail>=2 and state['phase']=='shop':a=next(iter(available_actions(state,'next_wave')),None)
    else:a=self.decide(state)
    if a:
     role=a['role'];sequence+=1
     server.send(ui_action_message(str(a['id']),sequence),timeout_sec=5)
     self.mark_sent(state,a);sent.append(role);last=time.time()
     pending=(role,signature(state),a)
     print('sent',state['wave']['number'],role,a.get('choice',{}).get('id',a['name']),state['counters']['materials'])
   state=server.wait_for_state(timeout_sec=10,after_tick=state['tick'])
   observed.append(state)
  return UiAutomationResult(state,sequence,observed,sent,confirmed)
def main():
 torch.set_num_threads(1);torch.manual_seed(1216)
 src=root/'models/online-learning-20261216-143229-two-hours-7gfh92uy/candidate_073728.zip'
 assert hashlib.sha256(src.read_bytes()).hexdigest()=='2ba94f60a4bd7319b0b11001b50ed9cc7e3dda96e2fac391ffa7333b59aead96'
 print('frozen',src.name,hashlib.sha256(src.read_bytes()).hexdigest())
 model=load_temporal_checkpoint(str(src),device='cpu')
 cfg=load_config()
 env=BrotatoApiEnv(cfg,vectorizer=HierarchicalCombatVectorizer(),state_hz=24)
 env.ui_controller=Live(build_profile='ranged_sustain',decision_log_path=d/'shop.jsonl')
 try:
  s=env.server.wait_for_state(timeout_sec=20)
  print('initial',s['phase'],s['wave'])
  assert s['phase'] in ('game_over','victory') or s['wave']['number']==1
  proc=subprocess.Popen([sys.executable,'-B',str(d/'record.py')],cwd=d)
  time.sleep(1)
  assert proc.poll() is None
  obs,_=env.reset()
  assert env.last_state['wave']['number']==1,env.last_state['wave']
  w=0
  with (d/'combat.jsonl').open('a',buffering=1) as f:
   while True:
    s=env.last_state
    if s['wave']['number']!=w:
     w=s['wave']['number'];print('wave',w,time.time(),s['phase'],s['player']['health'])
    f.write(json.dumps([time.time(),w,s['phase'],s['player']['health'],s['counters']['kills'],s['counters']['materials']])+'\n')
    if s['dead'] or s.get('victory') or s['player']['health']<=0:break
    a,_=model.predict(obs,deterministic=False)
    obs,_,done,trunc,info=env.step(int(a.item()))
    if trunc:raise RuntimeError('truncation')
   print('terminal',s['phase'],s['wave'],s['counters'])
 finally:env.close()
try:main()
except BaseException:traceback.print_exc()
