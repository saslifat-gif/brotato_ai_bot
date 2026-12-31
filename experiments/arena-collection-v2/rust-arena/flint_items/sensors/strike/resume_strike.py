"""Finish the interrupted 1M job, without changing its records."""
from train_strike import *
ORIGINAL=RUN
RUN=ROOT/'runs/flint-strike1-resume-90610001'
def main():
    prior.GOAL=GOAL
    saved=sw.read(ORIGINAL/'manifest.json')
    assert saved['sources']==pins() and not (ORIGINAL/'STOP').exists()
    ck=ORIGINAL/'batch-01'
    a=sw.read(ck/'checkpoint.json')
    assert a['hash']==digest(ck/'joint.pt') and a['updates']==98 and not a['mpc'] and not a['fallback']
    assert a['steps']==a['metrics']['policy_calls']==602156
    assert not (ORIGINAL/'batch-02').exists()
    assert saved['initial']==digest(ORIGINAL/'initial.pt')
    RUN.mkdir(exist_ok=False)
    import shutil
    shutil.copy2(ORIGINAL/'initial.pt',RUN/'initial.pt')
    shutil.copytree(ck,RUN/'batch-01')
    saved.update(resume_from=a['hash'],resume_script=digest(Path(__file__)),new_start=90610001,optimizer_reset_after_batch=1)
    save(RUN/'manifest.json',saved)
    print('Attack V4 | Continuing 1M joint job | MPC off | verified',a['hash'])
    print('Restored 602,156 decisions, 98 updates, 5/48 wins | AdamW moments reset')
    torch.manual_seed(90610001)
    stats=training_stats()
    roll=make(stats,ck)
    net=make(stats,ck).requires_grad_(True).cuda()
    update_memory=memory(net)
    assert all(torch.equal(v,net.state_dict()[k].cpu()) for k,v in roll.named_parameters())
    assert torch.allclose(roll.forecast.keys,net.forecast.keys.cpu(),atol=.001)
    upload(roll,cpu_state(net))
    initial=torch.load(ORIGINAL/'initial.pt',map_location='cpu',weights_only=True)
    opt=torch.optim.AdamW(groups(net),weight_decay=.01)
    hook=opt.register_step_post_hook(update_memory)
    start=time.monotonic()-a['elapsed']
    steps,count,wins,states,updates,shop_samples,shop_calls=[a[k] for k in ('steps','campaigns','wins','samples','updates','shop_samples','shop_calls')]
    history=[a]
    with session(roll,learn=True) as e:
        if not e.learn or e.calibrating:
            raise RuntimeError("Joint trainer requires movement and shop sampling")
        while steps<GOAL:
            if (RUN/'STOP').exists():
                print('Stopped at joint checkpoint boundary.');return
            k=len(history)+1
            n=48 if not steps else min(48,max(8,math.ceil((GOAL-steps)*count/steps)))
            ids=list(range(90610001+count-48,90610001+count-48+n))
            assert ids[-1]<90710001
            print(f'Batch {k:02} | {steps:,}/{GOAL:,} decisions | {wins}/{count} training clears',flush=True)
            rows,calls=run_batch(e,ids,steps)
            metrics=report(rows)
            metrics.update(motion_totals(rows))
            print('Enemy motion:',motion_totals(rows),'| MPC calls',metrics['mpc_calls'],flush=True)
            assert metrics['moves']==calls==metrics['policy_calls'] and metrics['mpc_calls']==0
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
                fallback=False,mpc=False,max_delta=float(e.max_delta))
            history.append(info)
            save(ck/'checkpoint.json',info)
            save(RUN/'progress.json',dict(phase='done' if steps>=GOAL else 'training',**info))
            print(f"CHECKPOINT {k:02} | {steps:,}/{GOAL:,} ({steps/GOAL:.1%}) | D5 {metrics['wins']}/{n} | wave {metrics['mean_wave']:.2f} | damage {metrics['mean_damage']:.1f} | income {metrics['mean_income']:.1f}")
            print('Verified parameter changes:',{k:round(v,6) for k,v in deltas.items()},'|',updates,'updates |',round(steps/info['elapsed']),'steps/s',flush=True)
    hook.remove()
    assert steps==sum(v['metrics']['moves'] for v in history)
    assert [s for v in history for s in v['seeds']]==a['seeds']+list(range(90610001,90610001+count-48))
    save(RUN/'training.json',history)
    print('Training complete. Frozen paired checks; no deployment.',flush=True)
    subprocess.run([sys.executable,'-B','-u',str(D/'paired_resume.py')],check=True)

if __name__=='__main__':main()
