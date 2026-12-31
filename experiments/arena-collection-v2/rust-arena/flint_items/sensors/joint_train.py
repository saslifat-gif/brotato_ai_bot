"""Queued 10M joint training. No changes to other jobs, no live adapter."""
from joint import *
from torch.nn.utils import clip_grad_norm_
import time,psutil,os,gc
GOAL=10_000_000
EPOCHS=2

def pins():
    return dict(**d.pins(),**{q.name:digest(q) for q in (HERE/'joint.py',Path(__file__),sensors_path())})
def sensors_path():return d.sensors.OUT/'forecast-v2.pt'

def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def upload(net,state):
    addr=[v.data_ptr() for v in net.state_dict().values()]
    net.load_state_dict(state,strict=True)
    assert [v.data_ptr() for v in net.state_dict().values()]==addr
    net.forecast._fresh=net.forecast.versions()

def arrays(e):
    batches=[row for wave in e.records for part in wave.values() for row in part]
    move=[torch.from_numpy(np.concatenate(z)).cuda() for z in zip(*batches)]
    shop=[torch.from_numpy(np.stack(z)).cuda() for z in zip(*e.shop_samples)]
    assert len(move)==6 and len(shop)==5
    e.records.clear();e.shop_samples.clear()
    assert move[0].shape[1]==FULL and move[1].shape[1]==9 and move[4].min()>=0 and move[4].max()<9
    assert shop[2].shape[1]==144+len(HISTORY)
    return move,shop

def losses(net,move,shop,weights):
    x,damage,prev,adj,actions,ids=move
    raw,logits,risk=net.combat(x)
    target=(damage>0).float()
    ce=F.binary_cross_entropy_with_logits(logits,target)
    correction=F.binary_cross_entropy(risk.clamp(1e-6,1-1e-6),target)
    # Preserve the actual melee prior and action sampling distribution.
    old=x[:,1360:1369]-adj
    current=old+1.1*(prev-raw)
    kl=F.kl_div(current.log_softmax(-1),old.softmax(-1),reduction='batchmean')
    def weighted(pred,y,index):
        w=weights[index.long()]
        return (F.cross_entropy(pred,y.long(),reduction='none')*w).sum()/w.sum()
    actor=weighted(current,actions,ids)
    cards,mask,hist,selected,owner=shop
    pred=net.offer(cards,mask,hist)
    choice=weighted(pred,selected,owner)
    loss=.55*actor+1.5*kl+.8*ce+.55*correction+.45*choice
    return loss,torch.stack([actor,ce,correction,choice,kl]).detach(),(raw.detach()-prev).abs().max()

def groups(net):
    return [dict(params=list(getattr(net,k).parameters()),lr=v) for k,v in zip(GROUPS,RATES)]
def norms(net):
    return {k:float(torch.stack([z.grad.square().sum() for z in getattr(net,k).parameters() if z.grad is not None]).sum().sqrt()) for k in GROUPS}

def optimize(net,opt,e,rows):
    move,shop=arrays(e)
    nm,ns=len(move[0]),len(shop[0])
    weights=torch.tensor([.25+2*d.reward(r) for r in rows],device='cuda',dtype=torch.float32)
    logs=[];net.train()
    for epoch in range(EPOCHS):
        split=torch.randperm(nm,device='cuda').split(256)
        assert ns>=len(split)
        for i,j in zip(split,torch.randperm(ns,device='cuda').tensor_split(len(split))):
            opt.zero_grad(set_to_none=True)
            loss,report,drift=losses(net,[z[i] for z in move],[z[j] for z in shop],weights)
            if not logs:
                replay=float(drift)
                assert replay<.003,('cost replay',replay)
            loss.backward()
            clip_grad_norm_(net.parameters(),.65,error_if_nonfinite=True)
            if not logs:
                grad=norms(net)
                assert all(0<v<1 for v in grad.values()),grad
            opt.step()
            logs.append(report)
        print(f'Epoch {epoch+1} / {EPOCHS} | movement, damage, refined risk, shop, KL:',[round(v,5) for v in torch.stack(logs[-len(split):]).mean(0).tolist()],flush=True)
    net.eval()
    assert net.forecast._fresh==net.forecast.versions()
    return dict(states=nm,branches=9*nm,shops=ns,updates=len(logs),grad=grad,replay=replay,
            loss=torch.stack(logs).mean(0).tolist())

def run_batch(e,ids,params,offset):
    gameset=games(ids,params)
    def display(msg,*args,**kwargs):
        if isinstance(msg,str):msg=msg.replace('test steps','active training steps')
        print(msg,*args,**kwargs)
    e.menu_calls=0
    with patch.object(g.t,'print',display,create=True):
        rows,n=g.t.play(e,gameset,False,offset,'JOINT')
    assert [r['seed'] for r in rows]==ids and sum(r['shop_calls'] for r in rows)==e.menu_calls
    assert all(x['collector'] and x['revised'] for x in rows)
    g.b.joblib.verify(rows)
    return rows,n

def check():
    torch.manual_seed(SMOKE)
    stats=training_stats()
    roll=make(stats);net=make(stats)
    upload(net,roll.state_dict())
    net.requires_grad_(True).cuda().train()
    print('Component sizes:',roll.counts())
    with session(roll) as e:
        batch=games(range(SMOKE+50,SMOKE+66),d.DEFAULT)
        with torch.no_grad():
            rows,_=e.combat(batch,1)
            for game,row in zip(batch,rows):
                game.log.append(dict(tiers=[1],**{k:int(row[k]) for k in ('ticks','income','bonus','kills','damage')}))
                g.f.r.finish_wave(game,row)
            menus(e,[v for v in batch if v.phase!='done'])
        move,shop=arrays(e)
        loss,report,err=losses(net,move,shop,torch.ones(16,device='cuda'))
        assert err<.003,err
        loss.backward()
        grad=norms(net)
        assert all(math.isfinite(v) and v>0 for v in grad.values())
        print('Verified nonzero gradients without optimizing:',grad)
        print('Smoke: states',len(move[0]),'shop choices',len(shop[0]),'replay delta',float(err))
        assert all(v.prior_wave==1 for v in batch)
        with torch.no_grad():
            x,mask,h=shop[:3]
            a=net.offer(x,mask,h)
            changed=h.clone();changed[:,144:]+=1
            assert not torch.equal(a,net.offer(x,mask,changed))
            raw=move[0].clone()
            before=net.combat(raw)
            raw[:,1370]=.01
            after=net.combat(raw)
            assert all(not torch.equal(u,v) for u,v in zip(before,after))
        print('PASS: shared context reaches every combat head and completed-wave history affects shopping')

def wait_lock():
    print('Waiting for direct MPC search to finish. No GPU arenas or optimizer allocated.',flush=True)
    current=0
    while not (d.OUT/'locked.json').is_file():
        if (RUN/'STOP').exists() or (d.OUT/'STOP').exists():raise SystemExit('Stopped while queued')
        if not psutil.pid_exists(20940):raise RuntimeError('MPC search exited without a final lock')
        if (d.OUT/'progress.json').is_file():
            progress=sw.read(d.OUT/'progress.json')
            if current!=progress['steps']:
                current=progress['steps']
                print(f"Queue | MPC {current:,}/{d.GOAL:,} | joint 0/{GOAL:,}",flush=True)
        time.sleep(5)
    locked=sw.read(d.OUT/'locked.json')
    assert locked['steps']>=d.GOAL and locked['frozen']==d.PINS
    assert sw.read(d.OUT/'manifest.json')['hashes']==d.pins()
    assert sw.read(RUN/'queue.json')['sources']==pins()
    return [locked['costs'][k] for k in d.NAMES]

def main():
    RUN.mkdir(exist_ok=False)
    save(RUN/'queue.json',dict(goal=GOAL,sources=pins(),mpc=d.OUT.name,train=TRAIN,validation=VAL,test=TEST))
    print('JOINT 10M | Loud Ghost Flint D5 | shared encoder + actor + forecast + refiner + shop')
    params=wait_lock()
    torch.manual_seed(TRAIN)
    assert torch.cuda.is_available()
    stats=training_stats()
    net=make(stats).requires_grad_(True).cuda()
    roll=make(stats)
    initial=cpu_state(net)
    upload(roll,initial)
    opt=torch.optim.AdamW(groups(net),weight_decay=.01)
    hook=net.forecast.bind_optimizer(opt)
    print('Starting training | fixed direct MPC |',torch.cuda.get_device_name(0),net.counts(),flush=True)
    torch.save(initial,RUN/'initial.pt')
    save(RUN/'manifest.json',dict(sources=pins(),params=net.counts(),rates=dict(zip(GROUPS,RATES)),history=HISTORY,
        initial=digest(RUN/'initial.pt'),mpc=d.name(params),mpc_pin=digest(d.OUT/'locked.json'),frozen_costs=True,
        start=TRAIN,goal=GOAL,validation=VAL,test=TEST,epochs=EPOCHS,interval=48,
        method='outcome-weighted action and shopping imitation + one-second counterfactual damage losses',fallback=False))
    start=time.monotonic()
    steps=count=wins=states=updates=shop_samples=shop_calls=0
    history=[]
    with session(roll) as e:
        while steps<GOAL:
            if (RUN/'STOP').exists():
                print('Stopped at joint checkpoint boundary.');return
            k=len(history)+1
            n=128 if not steps else min(128,max(12,math.ceil((GOAL-steps)*count/steps)))
            ids=list(range(TRAIN+count,TRAIN+count+n))
            assert ids[-1]<VAL
            print(f'Batch {k:02} | {steps:,}/{GOAL:,} decisions | {wins}/{count} training clears',flush=True)
            rows,calls=run_batch(e,ids,params,steps)
            metrics=p.metrics(rows)
            assert metrics['moves']==calls==metrics['mpc_calls']
            ck=RUN/f'batch-{k:02}';ck.mkdir()
            save(ck/'episodes.json',rows)
            learn=optimize(net,opt,e,rows)
            steps+=calls;count+=n;wins+=metrics['wins'];shop_calls+=metrics['shop_calls']
            states+=learn['states'];shop_samples+=learn['shops'];updates+=learn['updates']
            state=cpu_state(net)
            deltas={k:math.sqrt(sum(float((state[name]-initial[name]).square().sum())
                     for name,_ in net.named_parameters() if name.startswith(k+'.'))) for k in GROUPS}
            assert all(math.isfinite(v) and v>0 for v in deltas.values()),deltas
            torch.save(state,ck/'joint.pt')
            sha=digest(ck/'joint.pt')
            loaded=torch.load(ck/'joint.pt',map_location='cpu',weights_only=True)
            assert all(torch.equal(v,loaded[name]) for name,v in state.items())
            upload(roll,loaded)
            assert digest(ck/'joint.pt')==sha
            info=dict(batch=k,checkpoint=ck.name,hash=sha,steps=steps,goal=GOAL,campaigns=count,wins=wins,seeds=ids,
                samples=states,branches=9*states,updates=updates,shop_calls=shop_calls,shop_samples=shop_samples,
                delta=deltas,train=learn,metrics=metrics,elapsed=time.monotonic()-start,
                fallback=False,mpc=d.name(params),max_delta=float(e.max_delta))
            history.append(info)
            save(ck/'checkpoint.json',info)
            save(RUN/'progress.json',dict(phase='done' if steps>=GOAL else 'training',**info))
            print(f"CHECKPOINT {k:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | D5 {metrics['wins']}/{n} | wave {metrics['mean_wave']:.2f} | damage {metrics['mean_damage']:.1f} | income {metrics['mean_income']:.1f}")
            print('Verified parameter changes:',{k:round(v,6) for k,v in deltas.items()},'|',updates,'updates |',round(steps/info['elapsed']),'steps/s',flush=True)
    hook.remove()
    assert steps==sum(v['metrics']['moves'] for v in history)
    assert [s for v in history for s in v['seeds']]==list(range(TRAIN,TRAIN+count))
    save(RUN/'training.json',history)
    print('Training complete. Evaluation calls are separate. No deployment.')

if __name__=='__main__':
    if '--check' in sys.argv:check()
    else:main()
