"""Live bridge for Lich-Sharp-Tooth-Windows, brawl."""
from v4 import hf_move,wr_v2
from v4.hf_move import np,torch,ct,deque,ShotTracker,small_net,live_refiner
from brotato_ai.domain.actions import ACTION_VECTORS
from types import SimpleNamespace as NS
from collections import Counter
from pathlib import Path
import hashlib,json,sys
import wr_policy as wr
D=Path(__file__).resolve().parents[2]/'tooth-live-1'
LIB=D
sys.path.insert(0,str(D))
from v4.tooth_rank import rank
def pins():
    out=wr_v2.pins()
    meta=json.loads((D/'tooth/trained/trained.json').read_bytes())
    if (meta['character'],meta['starting_weapon'],meta['danger'])!=('lich','weapon_sharp_tooth_1',5):raise ValueError('Wrong checkpoint')
    h=meta['hashes']
    for file in ('temporal.pt','refiner.pt','jepa.pt','wr-shop.pt'):
        data=(D/'tooth/trained'/file).read_bytes()
        if hashlib.sha256(data).hexdigest()!=h[file]:raise ValueError(file)
        out[file]=h[file]
    for file in [D/f for f in ('turn.cpp','route.cpp','lich.py','choice.json','runner.py','pressure.py')]+[LIB/'live.cpp',LIB/'live.dll',Path(__file__),Path(__file__).with_name('tooth_rank.py'),Path(__file__).with_name('tooth_run.py')]:
        out[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    return out
def load(net,file):
    net.load_state_dict(torch.load(D/'tooth/trained'/file,map_location='cpu',weights_only=True),strict=True)
    return net.eval().requires_grad_(False)
def style(w):
    p,a=10,4
    if w in (11,14,19,20):p*=.65;a*=1.6
    return (7.5 if w<13 else 4.5,1.9,-p,a,1.1,.66)
def tier_of(name):
    return int(name[-1]) if name in {f'weapon_sharp_tooth_{i}' for i in range(1,5)} else 0
class Movement(wr_v2.Movement):
    def __init__(self,output=None):
        super().__init__(output)
        for m,f in [(self.model,'temporal.pt'),(self.jepa,'jepa.pt'),(self.refiner,'refiner.pt')]:load(m,f)
        self.dirs=np.array([ACTION_VECTORS[i] for i in range(9)],'d')
        self.radius=np.array([.70,6,2.5,1,1,.65],'d')
        self.styles={i:np.array(style(i),'d') for i in range(1,21)}
        self.live=ct.CDLL(str(LIB/'live.dll'))
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.live.guide.argtypes=[f,ct.c_int,d,f,d,f]
        self.live.guide.restype=None
        self.live.route_live.argtypes=[f,ct.c_int,d,ct.c_int,ct.c_int,d]
        self.live.route_live.restype=ct.c_int

    @torch.inference_mode()
    def predict(self,state,prev):
        p=state['player']
        pos=p.get('position') or {}
        arena=state.get('arena') or {}
        wave=state['wave']
        width,height=arena.get('width') or 2048,arena.get('height') or 1536
        x,y=pos.get('x',width*.5),pos.get('y',height*.5)
        speed=(state.get('combat') or {}).get('move_speed') or 450
        frame=self.frame
        frame[0]=(x,y,width,height,p.get('health') or 0,p.get('max_health') or 1,
                  speed,prev,wave['number'],wave.get('duration') or 60)
        n=1
        for kind,key,limit in ((1,'enemies',120),(2,'projectiles',40),
                               (3,'attack_indicators',64),(4,'pickups',96)):
            items=[a for a in (state.get(key) or ()) if a.get('position') and not a.get('dead')]
            if kind==2:
                items=[a for a in items if a.get('hostile',True) and
                       a.get('id')!='res://projectiles/explosion.tscn']
                self.shot_velocities=self.tracker.observe(state,items)
            elif kind==3:
                items=[a for a in items if a.get('slash_frames') or a.get('shape')=='circle']
            elif kind==4:
                items=[a for a in items if a.get('category')=='material']
            if len(items)>limit:
                items.sort(key=lambda a:(a['position']['x']-x)**2+(a['position']['y']-y)**2)
            for a in items[:limit]:
                q=a['position']
                v=a.get('velocity') or {}
                if kind==2:
                    v=self.shot_velocities.get(a.get('runtime_id'),v)
                r=a.get('radius') or (17 if kind==2 else 20 if kind==1 else 0)
                frame[n]=(kind,q['x'],q['y'],v.get('x') or 0,v.get('y') or 0,r,
                          (a.get('contact_damage') or 7) if kind==1 else (a.get('rotation') or 0),
                          a.get('time_to_activate') or 0,a.get('duration') or .12, (a.get("health") or 1) if kind==1 and (a.get("is_boss") or a.get("is_elite")) else 0)
                n+=1
        if self.wave!=wave['number']:
            self.past.clear()
            self.wave=wave['number']
            self.still=0
        combat=state.get('combat') or {}
        if combat.get('character_id') not in (None,'character_lich'):raise ValueError('Unexpected active character')
        reach=combat.get('weapon_range') or 400
        c=np.array([state['counters']['materials'],frame[0,9]-wave['time_left'],bool(wave.get('is_horde')),np.count_nonzero(frame[1:n,9]),self.still],'f')
        x=np.zeros((1,216),'f')
        near=np.zeros((1,64),'f')
        base=np.zeros((1,10),'f')
        self.lib.observe_live(frame,n,c,x,near,base)
        if base[0,9]!=0:raise RuntimeError("Unexpected income stance")
        self.stance_bonus=float(base[0,9])
        x,near,base=map(torch.from_numpy,(x,near,base))
        h=torch.stack([self.past[-min(age,len(self.past))] for age in small_net.AGES],1) if self.past else x[:,None].expand(-1,5,-1)
        self.past.append(x)
        short=12*self.model(x,h).sigmoid()
        draft=live_refiner.proposal(base,short)
        z=self.jepa.predict(x,h,near)
        _,risk=self.refiner(z,draft,x,near,self.jepa.readout)
        cost=short+8*(risk-risk[:,:1])
        params=np.array([3.0*np.clip((frame[0,4]/frame[0,5]-.45)/.4,0,1),np.clip(reach*.70,195,350),.12,0,0],'f')
        report=np.zeros(6,'f')
        self.live.guide(frame,n,self.dirs,cost.numpy(),self.styles[self.wave],base.numpy())
        self.lib.pressure(cost.numpy(),params,report)
        probs=live_refiner.proposal(base,cost)[0].softmax(0)
        a=int(torch.multinomial(probs,1))
        b=self.lib.choose_live(a,probs.numpy(),self.diag)
        if self.wave in (14,19):b=self.live.route_live(frame,n,self.dirs,b,a,self.radius)
        self.steps+=1
        if self.output and (self.steps%24==1 or a!=b):
            with (self.output/'mpc-live.jsonl').open('a') as f:
                print(json.dumps(dict(wave=self.wave,calls=self.steps,stance=self.stance_bonus,proposed=a,planned=b,searches=int(self.diag[1]),changes=int(self.diag[2]))),file=f)
        return b,None,probs[b].log()

class Shop:
    def __init__(self):
        self.steps=0
        self.net=load(wr.ShopTransformer(),'wr-shop.pt')
    def choose(self,menu,state,saved):
        from v4.ui_automation import available_actions
        from v4.rounded_menu import label
        phase=state['phase']
        up=phase=='upgrade'
        if phase not in ('shop','upgrade'):return None
        w=state['wave']['number']
        saved=saved or {}
        roll=menu.upgrade_rolls if up else menu._shop_rerolls
        paid=roll if up else saved.get('paid',roll)
        fee=wr.reroll_fee(w,paid,0 if up else saved.get('free',0),menu.stats.get('reroll_price_reduction',0))
        build=state['build']
        if build['character_id']!='character_lich':raise ValueError('Lich required')
        guns=tuple(tier_of(g['id']) for g in build['weapons'])
        if not guns or not all(guns):raise ValueError('Sharp Tooth only')
        b=wr.Build(w,guns,Counter(menu.stats),Counter(i['id'] for i in build['items']),max(1,menu.hp or 1))
        cash=state['counters']['materials']
        acts={};cards={}
        for a in available_actions(state,'upgrade_choice' if up else 'buy'):
            c=a.get('choice')
            if not c or len(cards)>=4:continue
            name=c['id']
            tier=tier_of(name)
            if not up:
                if a['name']!='BuyButton' or not c.get('affordable') or not 0<=c.get('price',-1)<=cash:continue
                if (a['id'],name,cash) in menu.rejected or (name.startswith('weapon_') and not tier):continue
            delta=wr.stat_changes(c)
            delta.update({k:v for k,v in wr.side(c).items() if k in wr.SIDE})
            i=len(cards)
            cards[i]=dict(id=name,weapon=bool(tier),tier=tier-1,delta=delta,price=c.get('price',0))
            acts[i]=a
        rolls=available_actions(state,'reroll')
        if not up:
            if rolls and roll<8 and fee<=cash:acts[4]=rolls[0]
            nxt=available_actions(state,'next_wave')
            if nxt:acts[5]=nxt[0]
        if not acts:return None
        ids=list(acts)
        # Match runner.offers' shared tier tokens, retaining the real native buttons.
        tokens=[]
        for i,a in acts.items():
            if i in cards and cards[i]['weapon']:
                a=dict(a,choice=dict(a['choice'],id='weapon_smg_'+str(cards[i]['tier']+1)))
            tokens.append(a)
        _,logits=wr.decide(self.net,(b,cash,paid,fee,up,tokens))
        if up and rolls and paid<4 and fee<=cash:
            ids.append(4)
            acts[4]=rolls[0]
            logits.append(0.)
        m=NS(wave=w,phase=phase,paid=paid,fee=fee,build=NS(limit=6,character='character_lich',effective=lambda:b.stats,cash=cash,weapons=guns),cards=cards,cost=lambda c:c['price'])
        pick=rank(m,ids,logits,'brawl')
        self.steps+=1
        with (menu.output/'tooth-shop.jsonl').open('a') as f:
            print(json.dumps(dict(wave=w,selected=pick,legal=ids,logits=logits,button=acts[pick]['id'],choice=(acts[pick].get('choice') or {}).get('id'))),file=f)
        return label(acts[pick],'tooth_brawl_shop',logits[ids.index(pick)])
