"""Rust combat / Python frozen inference and economy. Never connects to a game."""
from arena import Wave, opening, ROOT, HERE,read
from collections import Counter
from pathlib import Path
import argparse,json,sys,time,hashlib
sys.path.insert(0,str(ROOT/'offline-loud-w17-pursuit'))
import runner as r
from common_arena.economy import Build, Market
from v4 import loud_move
from live_rank import rank
torch=r.torch

def check():
    pins=loud_move.pins()
    if pins!=read(ROOT/'trial-marathon/loud-pins.json'):
        raise RuntimeError('Unapproved controller, stopped')
    return {k:v for k,v in pins.items() if k.endswith('.pt') or k in ('loud_move.py','live_rank.py','live.dll','rounded.dll')}

def play(seed,w,scenario,policy,trace=False):
    torch.manual_seed(seed*23+w)
    policy.wave=None
    policy.tracker=loud_move.ShotTracker()
    prev=0;start=policy.steps
    checkpoints=[]
    with Wave(seed,w,**scenario) as env:
        while True:
            a=int(policy.predict(env.state(),prev)[0])
            status=env.step(a);prev=a
            if trace:
                q=env.result()
                if status or int(q['ticks'])%144==0:
                    checkpoints.append({k:q[k] for k in ('elapsed','hp','kills','damage','enemies','fired','hits','spawned','buffs')})
            if status:break
        row=env.result()
    if policy.steps-start!=row['ticks']:raise RuntimeError('Movement calls do not match ticks')
    if trace:row['checkpoints']=checkpoints
    return row

def shop(menu,net):
    while menu.phase!='done':
        if len(menu.events)>=512:raise RuntimeError('Unresolved menu')
        ids,features=r.offers(menu)
        scores=net(torch.tensor(features,dtype=torch.float32)[None],
                   torch.zeros((1,len(ids)),dtype=torch.bool))[0].cpu().numpy()
        if menu.phase=='upgrade' and menu.mask()[4] and menu.paid<4:
            ids=ids+[4];scores=[*scores,0.]
        choice=rank(menu,ids,scores,'burst')
        if choice not in ids or not menu.mask()[choice]:raise ValueError('Illegal shop decision')
        menu.act(choice)

@torch.no_grad()
def campaign(seed,policy,net):
    b=Build(7)
    if b.character!='character_loud' or b.weapons!=[('weapon_slingshot',0)]:raise ValueError('Wrong character')
    b.danger=5;b.weapons=[('weapon_smg',0)]
    rows=[];purchases=[]
    for w in range(1,21):
        s=b.effective()
        s['hp_cap']=b.hp_cap
        s['remove_speed']=5*b.items['item_ugly_tooth']
        if b.items['item_sharp_bullet']:
            s['piercing']=max(s['piercing'],1);s['piercing_damage']=-20
        s['torture']=5*b.items['item_torture']
        s['blood_donation']=b.items['item_blood_donation']
        start=max(1,min(b.hp,round(b.hp*(1+b.stats.pop('hp_start_next_wave',0)/100))))
        data=dict(stats=s,weapons=b.guns(),cash=b.cash,bank=b.bank,level=b.level,xp=b.xp,hp=start)
        row=play(seed,w,data,policy)
        row.update(start_hp=start,start_cash=b.cash,weapons=list(b.weapons))
        rows.append(row)
        if row['outcome']=='death' or w==20:break
        level=b.level
        b.cash,b.bank,b.xp,b.level=int(row['cash']),int(row['bank']),row['xp'],int(row['level'])
        b.stats['max_hp']+=b.level-level
        b.harvest()
        menu=Market(b,w,seed,b.level-level,int(row['crates']))
        shop(menu,net)
        purchases.extend(menu.events)
    return dict(seed=seed,outcome=rows[-1]['outcome'],wave=rows[-1]['wave'],waves=rows,events=purchases,shop_calls=len(purchases))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--opening',type=int,help='Recorded build; omit for continuous campaign')
    p.add_argument('--wave',type=int,default=17)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists() or not 1<=a.count<=256 or not 0<=a.seed<2**56:p.error('Use a fresh output path, valid seed and 1-256 runs')
    pins=check()
    policy=loud_move.Movement()
    net=loud_move.Shop().net if not a.opening else None
    result=[];t=time.monotonic()
    for seed in range(a.seed,a.seed+a.count):
        if a.opening:
            row=play(seed,a.wave,opening(a.opening,a.wave),policy,True)
        else:row=campaign(seed,policy,net)
        print(seed,row['outcome'],row['wave'],round(time.monotonic()-t,2),flush=True)
        result.append(row)
    with a.output.open('x') as f:
        json.dump(dict(source='offline Rust simulation',model=pins,opening=a.opening,
            calibration=hashlib.sha256((HERE/'profile.json').read_bytes()).hexdigest(),
            movement_calls=policy.steps,records=result),f,indent=2,allow_nan=False)
if __name__=='__main__':main()
