"""One frozen real Ghost Flint trial; not a series or promotion."""
from v4 import hf_move,wr_v2
from v4.hf_move import np,torch,ct,small_net,live_refiner
from brotato_ai.domain.actions import ACTION_VECTORS
from v4.ui_automation import available_actions
from v4.rounded_menu import label
from types import SimpleNamespace as NS
from collections import Counter
from pathlib import Path
import hashlib,json,math
import wr_policy as wr
from rules import rank,RollLedger,premium,FLINT

D=Path(__file__).resolve().parent
R=D.parents[1]/'rust-arena'
W=R/'runs/flint-blue10-86110001/training/batch-08/trained'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pins():
    hashes=read(W/'trained.json')['hashes']
    assert hashes==read(R/'runs/flint-gather-86350001/results.json')['hashes']
    assert all(sha(W/k)==h for k,h in hashes.items())
    out={'bootstrap-'+k:v for k,v in wr_v2.pins().items()}
    out.update(hashes)
    out.update({k:sha(D/k) for k in ('live.cpp','flint.dll','rules.py','adapter.py','run.py')})
    return out
def load(net,name):
    net.load_state_dict(torch.load(W/name,map_location='cpu',weights_only=True),strict=True)
    return net.eval().requires_grad_(False)

class Movement(wr_v2.Movement):
    def __init__(self,output=None):
        super().__init__(output)
        for m,k in [(self.model,'temporal.pt'),(self.jepa,'jepa.pt'),(self.refiner,'refiner.pt')]:load(m,k)
        self.dirs=np.array([ACTION_VECTORS[i] for i in range(9)],'d')
        self.styles={w:np.array((6,2.7,-6,8,1.1,.62),'d') for w in range(1,21)}
        self.routes={w:np.array((.51,4.8,2.4,1.,2.,.49) if w>=4 else (0.,)*6,'d') for w in range(1,21)}
        q=read(R/'runs/flint-wb-83110001/locked.json')['config']
        self.routes[9]=np.array([q['radius'],q['orbit'],q['risk'],q['inertia'],2,q['lookahead']],'d')
        self.live=ct.CDLL(str(D/'flint.dll'))
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.live.guide.argtypes=[f,ct.c_int,d,f,d,f]
        self.live.guide.restype=None
        self.live.route_live.argtypes=[f,ct.c_int,d,ct.c_int,ct.c_int,d,ct.c_double,np.ctypeslib.ndpointer(dtype=np.uint64)]
        self.live.route_live.restype=ct.c_int
        self.telemetry=np.zeros(5,np.uint64)
        self.safe=False;self.score_wave=0;self.pickup=120.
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
        if combat.get('character_id') not in (None,'character_loud'):raise ValueError('Unexpected active character')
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
        model,jepa,refiner=self.model,self.jepa,self.refiner
        short=12*model(x,h).sigmoid()
        draft=live_refiner.proposal(base,short)
        z=jepa.predict(x,h,near)
        _,risk=refiner(z,draft,x,near,jepa.readout)
        cost=short+8*(risk-risk[:,:1])
        params=np.array([3.0*np.clip((frame[0,4]/frame[0,5]-.45)/.4,0,1),np.clip(reach*.70,195,350),.12,0,0],'f')
        report=np.zeros(12,'f')
        self.live.guide(frame,n,self.dirs,cost.numpy(),self.styles[self.wave],base.numpy())
        self.lib.pressure(cost.numpy(),params,report)
        probs=live_refiner.proposal(base,cost)[0].softmax(0)
        a=int(torch.multinomial(probs,1))
        b=self.lib.choose_live(a,probs.numpy(),self.diag)
        prior=b
        b=self.live.route_live(frame,n,self.dirs,b,a,self.routes[self.wave],self.pickup,self.telemetry)
        if not 0<=b<9:raise RuntimeError('invalid live action')
        self.health=frame[0,4]/max(1,frame[0,5])
        if self.score_wave!=self.wave:
            self.score_wave=self.wave;self.hp_last=frame[0,4];self.damage=0
        self.damage+=max(0,self.hp_last-frame[0,4])
        self.hp_last=frame[0,4]
        counts=state['counters']
        kills=counts.get('kills',0)
        roster=counts.get('roster_count',len(state.get('enemies',[])))
        self.safe=bool(self.health>=.75 and self.damage<=.45*frame[0,5] and kills>=4*roster)
        self.steps+=1
        if self.output and (self.steps%24==1 or a!=b):
            with (self.output/'mpc-live.jsonl').open('a') as f:
                print(json.dumps(dict(wave=self.wave,calls=self.steps,skill='flint-blue10-collector',pre_route=prior,collector=self.telemetry.tolist(),stance=self.stance_bonus,proposed=a,planned=b,searches=int(self.diag[1]),changes=int(self.diag[2]))),file=f)
        return b,None,probs[b].log()


class Shop:
    def __init__(self,move):
        self.move=move;self.ledger=RollLedger();self.steps=0
        self.net=load(wr.ShopTransformer(),'wr-shop.pt')

    @torch.inference_mode()
    def choose(self,menu,state,saved):
        phase=state['phase'];shop=phase=='shop';up=phase=='upgrade'
        w=int(state['wave']['number']);build=state['build']
        if build['character_id']!='character_loud':raise ValueError('character')
        held=build['weapons']
        if not held or any(g['id'] not in [FLINT+'_'+str(i) for i in range(1,5)] for g in held):
            raise ValueError('Only Ghost Flints permitted')
        guns=tuple(int(g['id'][-1]) for g in held)
        stats=Counter(menu.stats)
        for k,v in build.get('stats',{}).items():
            if isinstance(v,(int,float)) and k.startswith('stat_'):stats[k[5:]]=v
        cash=int(state['counters']['materials'])
        items=Counter(c['id'] for c in build.get('items',[]))
        extras=Counter()
        for c in build.get('items',[]):
            for e in c.get('effects',[]):
                if e.get('key') in ('pickup_range','enemy_health') and isinstance(e.get('value'),(int,float)) and not e.get('custom_key'):
                    extras[e['key']]+=e['value']
        stats.update({k:v-stats[k] for k,v in extras.items()})
        self.move.pickup=max(37,120*(1+stats['pickup_range']/100))
        roll=menu._shop_rerolls if shop else menu.upgrade_rolls if up else 0
        paid,free,_=self.ledger.observe(state,roll,saved) if shop else (roll,0,'other')
        fee=wr.reroll_fee(w,paid,free,stats['reroll_price_reduction'])
        acts={};cards={};net_acts=[]
        role='buy' if shop else 'upgrade_choice' if up else 'take_item'
        for a in available_actions(state,role):
            c=a.get('choice')
            if not c or len(cards)>=4:continue
            k=c['id'];tier=int(c.get('tier',0))
            if shop:
                if a['name']!='BuyButton' or not c.get('affordable') or not 0<=c.get('price',-1)<=cash:continue
                if (a['id'],k,cash) in menu.rejected:continue
            weapon=k.startswith('weapon_')
            if weapon and (k!=FLINT+'_'+str(tier+1) or (len(guns)>=6 and (tier>=3 or tier+1 not in guns))):continue
            d=Counter()
            for e in c.get('effects',[]):
                if not e.get('custom_key') and not e.get('stat_scaled') and isinstance(e.get('value'),(int,float)):
                    d[e.get('key','').removeprefix('stat_')]+=e['value']
            i=len(cards);acts[i]=a
            cards[i]=dict(id=k,kind='weapon' if weapon else 'upgrade' if up else 'item',
                weapon=FLINT if weapon else '',tier=tier,delta=d,price=c.get('price',0))
        rolls=available_actions(state,'reroll')
        if shop and rolls and roll<12 and (paid<8 or free>0) and fee<=cash:acts[4]=rolls[0]
        end=available_actions(state,'next_wave' if shop else 'recycle_item') if not up else []
        if end:acts[5]=end[0]
        if not acts:return None
        raw=[(6,9,12,20)[tier-1]+stats['melee_damage'] for tier in guns]
        hits=[dict(raw=v,damage=max(1,math.floor(.5+v*(100+stats['percent_damage'])/100))) for v in raw]
        hp=max(1,stats.get('max_hp',menu.hp or 1))
        b=NS(stats=stats,hp=hp,cash=cash,weapons=[(FLINT,i-1) for i in guns],effective=lambda:stats,
             items=items,flint_policy='guide',trial_calls=0,revised=True,comfort=self.move.safe,guns=lambda:hits,audit=Counter())
        view=NS(build=b,phase=phase,wave=w,cards=cards,paid=paid,fee=fee,
                cost=lambda c:c['price'] if 'price' in c else max(1,((10+w)*c['base']+10*w)*max(10,100+stats['items_price'])//1000))
        ids=list(acts)
        for i in ids:
            if i>=4:
                net_acts.append(dict(role='reroll' if i==4 else 'next_wave'));continue
            c=cards[i]
            # Same tier feature slot as in training. No native ID is changed.
            key='weapon_smg_'+str(c['tier']+1) if c['weapon'] else c['id']
            effects=[dict(key=k if k in wr.SIDE else 'stat_'+k,value=v) for k,v in c['delta'].items()]
            net_acts.append(dict(role='upgrade_choice' if not shop else 'buy',choice=dict(id=key,effects=effects,price=c['price'])))
        feats=wr.encode(wr.Build(w,guns,stats,items,hp),cash,paid,fee,not shop,net_acts)
        start=len(wr.KEYS)+10+len(wr.DELTA)+4+6
        for j,i in enumerate(ids):
            if i>=4:continue
            c=cards[i];delta=c['delta']
            feats[j][start:start+4]=[delta['lose_hp_per_second'],premium(view,c)/150 if c['kind']=='item' else 0,
                   delta['consumable_heal']+delta['heal_when_pickup_gold']/8,0]
        x=torch.zeros((1,6,100));mask=torch.ones((1,6),dtype=torch.bool)
        x[0,:len(ids)]=torch.tensor(feats);mask[0,:len(ids)]=False
        logits=self.net(x,mask)[0,:len(ids)].tolist()
        if not all(math.isfinite(x) for x in logits):raise ValueError('non-finite score')
        if up and rolls and paid<4 and fee<=cash:
            acts[4]=rolls[0];ids.append(4);logits.append(0.)
        if len(ids)==1:pick=ids[0]
        else:pick=rank(view,ids,logits,'loud')
        self.steps+=1
        selected=acts[pick]
        with (menu.output/'flint-shop.jsonl').open('a') as stream:
            print(json.dumps(dict(wave=w,phase=phase,selected=pick,legal=ids,button=selected['id'],
              choice=(selected.get('choice') or {}).get('id'),cash=cash,tiers=guns,stats=dict(stats),
              comfortable=b.comfort,audit=dict(b.audit),logits=logits)),file=stream)
        return label(selected,'loud_flint_shop',logits[ids.index(pick)])
