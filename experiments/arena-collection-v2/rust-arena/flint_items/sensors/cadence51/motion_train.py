"""Additional 10M decisions. Final parent weights, new memory, new AdamW moments."""
from motion_source import *
import math,psutil,time,subprocess
def pins():
    ck,last=parent()
    paths=[DLL,OUT/'motion.json',BASE/'volume_train.py',BASE/'volume_model.py',BASE/'geometry.json',
           D/'motion_source.py',D/'events.py',D/'motion_eval.py',D/'motion_charts.py',D/'motion_model.py',D/'motion_memory.py',Path(__file__),
           CAL/'memory.pt',CAL/'support.json',SOURCE/'training.json',ck/'joint.pt',
           prior.POLICY,prior.HERE/'policy_only.py',prior.HERE/'features.py',prior.HERE/'engine.py',
           prior.HERE.parent/'blue10.py',prior.HERE.parent/'market.py',prior.HERE.parent/'gather.py']
    return {q.name:digest(q) for q in paths}
def memory(net):
    meta=sw.read(CAL/'support.json')
    assert meta['dll']==digest(DLL) and meta['hash']==digest(CAL/'memory.pt')
    assert meta['source']==digest(D/'motion_memory.py') and meta['model']==digest(D/'motion_model.py')
    assert meta['events']==digest(D/'events.py') and meta['samples']==MEM
    assert meta['start']==parent()[1]['hash'] and meta['seed']==list(range(SUPPORT,SUPPORT+64))
    assert meta['optimizer_updates']==0 and not meta['fallback'] and not meta['metrics']['mpc_calls']
    z=torch.load(CAL/'memory.pt',map_location='cuda',weights_only=True)
    x,actions=z['x'],z['actions']
    net.forecast.populate_v2(x,z['y'],actions)
    return lambda *_:net.forecast.refresh(x,actions)

def main():
    RUN.mkdir(exist_ok=False)
    prior.GOAL=GOAL
    print('CADENCE 5.1 | JOINT 10M | Loud Ghost Flint D5 | shared encoder + actor + forecast + refiner + shop')
    print("No MPC search or orbit override. Collector and Sensor V2 safeguards enabled.",flush=True)
    ck0,last=parent()
    print('Continuing from',ck0.name,last['hash'],'| New AdamW, fresh seeds and 10M budget')
    save(RUN/'setup.json',dict(parent=last['hash'],steps=0,goal=GOAL,source=SOURCE.name,dll=digest(DLL)))
    subprocess.run([sys.executable,'-B','-u',str(D/'motion_memory.py')],check=True)
    if (RUN/'STOP').exists():raise SystemExit('Stopped after frozen sampling.')
    torch.manual_seed(TRAIN)
    assert torch.cuda.is_available()
    stats=training_stats()
    net=make(stats,ck0).requires_grad_(True).cuda()
    roll=make(stats,ck0)
    update_memory=memory(net)
    initial=cpu_state(net)
    parents=torch.load(ck0/'joint.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(initial[k],parents[k]) for k,_ in net.named_parameters())
    assert {k for k in initial if not torch.equal(initial[k],parents[k])}=={'forecast.keys','forecast.bias','forecast.values'}
    print('Verified identical starting parameters | refreshed 4096 corrected futures')
    upload(roll,initial)
    opt=torch.optim.AdamW(groups(net),weight_decay=.01)
    hook=opt.register_step_post_hook(update_memory)
    print('Starting training | MPC disabled |',torch.cuda.get_device_name(0),net.counts(),flush=True)
    torch.save(initial,RUN/'initial.pt')
    save(RUN/'manifest.json',dict(sources=pins(),params=net.counts(),rates=dict(zip(GROUPS,RATES)),history=HISTORY,
        initial=digest(RUN/'initial.pt'),motion=digest(DLL),parent=last['hash'],parent_checkpoint=ck0.name,parent_steps=last['steps'],mpc=False,optimizer_reset=True,route_override=False,
        start=TRAIN,goal=GOAL,validation=VAL,test=TEST,epochs=EPOCHS,interval=48,
        method='outcome-weighted action and shopping imitation + one-second counterfactual damage losses',fallback=False))
    start=time.monotonic()
    steps=count=wins=states=updates=shop_samples=shop_calls=0
    history=[]
    with session(roll,learn=True) as e:
        if not e.learn or e.calibrating:
            raise RuntimeError("Joint trainer requires movement and shop sampling")
        while steps<GOAL:
            if (RUN/'STOP').exists():
                print('Stopped at joint checkpoint boundary.');return
            k=len(history)+1
            n=32 if not steps else min(128,max(12,math.ceil((GOAL-steps)*count/steps)))
            ids=list(range(TRAIN+count,TRAIN+count+n))
            assert ids[-1]<VAL
            print(f'Batch {k:02} | {steps:,}/{GOAL:,} decisions | {wins}/{count} training clears',flush=True)
            rows,calls=run_batch(e,ids,steps)
            metrics=report(rows)
            metrics.update(motion_totals(rows))
            print('Enemy motion:',motion_totals(rows),'| MPC calls',metrics['mpc_calls'],flush=True)
            assert metrics['moves']==calls==metrics['policy_calls'] and metrics['mpc_calls']==0
            ck=RUN/f'batch-{k:02}';ck.mkdir()
            save(ck/'episodes.json',rows)
            assert e.records and e.shop_samples and sum(len(z) for part in e.records for z in part.values())>0
            learn=optimize(net,opt,e,rows)
            steps+=calls;count+=n;wins+=metrics['wins'];shop_calls+=metrics['shop_calls']
            states+=learn['states'];shop_samples+=learn['shops'];updates+=learn['updates']
            state=cpu_state(net)
            deltas={k:math.sqrt(sum(float((state[name]-initial[name]).square().sum())
                     for name,_ in net.named_parameters() if name.startswith(k+'.'))) for k in GROUPS}
            assert all(math.isfinite(v) and v>0 for v in deltas.values()),deltas
            torch.save(state,ck/'joint.pt')
            torch.save(dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state()),ck/'optimizer.pt')
            sha=digest(ck/'joint.pt')
            loaded=torch.load(ck/'joint.pt',map_location='cpu',weights_only=True)
            assert all(torch.equal(v,loaded[name]) for name,v in state.items())
            upload(roll,loaded)
            assert digest(ck/'joint.pt')==sha
            info=dict(batch=k,checkpoint=ck.name,hash=sha,steps=steps,goal=GOAL,campaigns=count,wins=wins,seeds=ids,
                samples=states,branches=9*states,updates=updates,shop_calls=shop_calls,shop_samples=shop_samples,
                optimizer_hash=digest(ck/'optimizer.pt'),delta=deltas,train=learn,metrics=metrics,elapsed=time.monotonic()-start,
                fallback=False,mpc=False,max_delta=float(e.max_delta))
            history.append(info)
            print(f"Batch survival W6 {sum(x['wave']>6 for x in rows)}/{n}, W9 {sum(x['wave']>9 for x in rows)}/{n} | shop calls {metrics['shop_calls']} | SHA256 {sha}",flush=True)
            save(ck/'checkpoint.json',info)
            save(RUN/'progress.json',dict(phase='done' if steps>=GOAL else 'training',**info))
            print(f"CHECKPOINT {k:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | D5 {metrics['wins']}/{n} | wave {metrics['mean_wave']:.2f} | damage {metrics['mean_damage']:.1f} | income {metrics['mean_income']:.1f}")
            print('Verified parameter changes:',{k:round(v,6) for k,v in deltas.items()},'|',updates,'updates |',round(steps/info['elapsed']),'steps/s',flush=True)
    hook.remove()
    assert steps==sum(v['metrics']['moves'] for v in history)
    assert [s for v in history for s in v['seeds']]==list(range(TRAIN,TRAIN+count))
    save(RUN/'training.json',history)
    print(f'Training complete: {steps:,} decisions, {updates} updates, {wins}/{count} training wins, {shop_calls} shop calls. Separate evaluation; no deployment.',flush=True)

if __name__=='__main__':main()
