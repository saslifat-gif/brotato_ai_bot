from experiment import *
OUT=ROOT/'runs/smg-fit-96810001'
N=27
def provenance():
    src=[D/k for k in ('model.py','experiment.py','data.py','compile.py')]
    src+=[ROOT/'flint_items/sensors/sickforce/profiles.py',c.base.POLICY,SOURCE/'joint.pt',SOURCE/'checkpoint.json',c.D/'events.py',c.BASE/'volume_model.py',c.OUT/'motion.json',
          ROOT/'flint_items/market.py',*(r.CODE/k for k in ['native.py','gear.py','prior.py','runner.py'])]
    return dict(resources=profiles.limits[gear.SMG],files={str(p.relative_to(ROOT.parent)):sha(p) for p in src},engine=pins(),
                profile={k:sorted(save[k]) for k in ('characters_unlocked','weapons_unlocked','upgrades_unlocked','items_unlocked')})
def main():
    init();net=load()
    OUT.mkdir(exist_ok=False)
    manifest=dict(inputs=provenance(),checkpoint=BASE,params=net.counts(),roster=ROSTER,stage=STAGES,
        arms=ARMS[:4],stride=120,horizon=10,seeds=list(range(96810001,96810001+N*3)),optimizer_updates=0,mpc=False,fallback=False)
    r.save(OUT/'manifest.json',manifest)
    e=Experiment(net,N*4)
    try:
        for batch in range(3):
            if (OUT/'STOP').exists():return
            pairs=[(k,arm) for k in manifest['seeds'][batch*N:(batch+1)*N] for arm in range(4)]
            print('Matched training trajectories block',batch+1,'of 3 | baseline / avoid / cautious / aggressive',flush=True)
            rows=e.play(pairs,120)
            assert all(w['knockback']==max(0,w['raw_kb']) for g in rows for w in g['waves'])
            print('SMG floor affected waves:',sum(w['raw_kb']<0 for g in rows for w in g['waves']),flush=True)
            assert len(rows)==4*N and all(g['wave']==20 or g['waves'][-1]['status']==1 for g in rows)
            data=[np.concatenate(x) for x in zip(*e.taps)]
            e.taps.clear()
            seed,arm,x,actions,state=data
            assert np.isfinite(x).all() and np.isfinite(state).all()
            assert (state[:,1:,8]>state[:,:1,8]).all()
            assert (state[:,1:,8]-state[:,:1,8]<=10).all()
            path=OUT/f'forks-{batch}.npz'
            np.savez(path,seed=seed,arm=arm,x=x,actions=actions,state=state)
            stat=dict(rows=rows,hash=sha(path),states=len(seed),futures=len(seed)*9,delta=e.delta,
                audit=audit(np.array([g['counts'] for g in rows]).sum(0)),calls=e.calls,shops=e.shops,
                latency_ms=np.percentile(np.array(e.latency)[:,0],[50,95,99]).tolist())
            r.save(OUT/f'block-{batch}.json',stat)
            print('Saved',len(seed),'snapshots | wins', [sum(g['win'] for g in rows[i::4]) for i in range(4)],flush=True)
        assert manifest['inputs']==provenance()
        r.save(OUT/'complete.json',dict(manifest=sha(OUT/'manifest.json'),blocks=[sha(OUT/f'block-{i}.json') for i in range(3)],
            calls=e.calls,shops=e.shops,updates=0))
    finally:e.close()
if __name__=='__main__':main()
