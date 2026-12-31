"""Validation and test never feed the optimizer. Uses the joint job's exact MPC."""
from joint_train import *
from mpc_validation import score,rank
V=list(range(VAL,VAL+256))
T=list(range(TEST,TEST+1000))
RULE='highest validation wins, then mean wave, lower damage/minute, earlier checkpoint'

def wait(path,pid):
    while not path.is_file():
        if (RUN/'STOP').exists() or (VALID/'STOP').exists():raise SystemExit('stop requested')
        if not psutil.pid_exists(pid) and not path.is_file():raise RuntimeError(('producer stopped',path))
        time.sleep(5)

@torch.no_grad()
def run(net,ids,params,folder,label):
    folder.mkdir()
    rows=[]
    with session(net,False) as e:
        for a in range(0,len(ids),128):
            if (VALID/'STOP').exists():raise SystemExit('validation stopped between batches')
            chunk=ids[a:a+128]
            e.menu_calls=0
            r,steps=g.t.play(e,games(chunk,params),False,0,label)
            assert sum(x['shop_calls'] for x in r)==e.menu_calls
            assert not e.records and not e.shop_samples
            g.b.joblib.verify(r)
            save(folder/f'episodes-{a//128+1:02}.json',r)
            rows.extend(r)
            print(f"{label} | {len(rows)}/{len(ids)} | wins {sum(x['outcome']!='death' for x in rows)} | mean wave {mean(x['wave'] for x in rows):.2f} | damage {mean(x['damage'] for x in rows):.1f}",flush=True)
        assert [x['seed'] for x in rows]==ids
        result=score(rows)
        result['max_delta']=float(e.max_delta)
        return result

def main():
    trainer=int(sys.argv[1])
    VALID.mkdir(exist_ok=False)
    assert len(set(V+T))==1256 and min(V+T)>TRAIN+50000
    assert not set(V+T).intersection(sw.read(tx.BLUE/'trained.json')['train_seeds'])
    assert not set(V+T).intersection(sw.read(d.sensors.OUT/'collection.json')['training_partition'])
    save(VALID/'protocol.json',dict(rule=RULE,ci='95% Wilson rates and Student t mean wave',
        validation=V,testing=T,source=RUN.name,code=digest(Path(__file__)),fallback=False,
        survival='All starts, W6/W9 require clearing the wave'))
    print('Joint validation queue | 256 fixed seeds per checkpoint | 1,000 separate final campaigns')
    print('Waiting for training to finish; no GPU arena allocated.',flush=True)
    wait(RUN/'training.json',trainer)
    info=sw.read(RUN/'manifest.json')
    assert info['sources']==pins() and info['mpc_pin']==digest(d.OUT/'locked.json')
    assert info['validation']==VAL and info['test']==TEST
    params=[info['mpc'][k] for k in d.NAMES]
    torch.manual_seed(VAL)
    history=sw.read(RUN/'training.json')
    assert history[-1]['steps']>=GOAL
    stats=training_stats()
    reports=[]
    for ck in history:
        assert set(ck['seeds']).isdisjoint(V+T) and ck['mpc']==info['mpc']
        i=ck['batch'];folder=RUN/ck['checkpoint']
        assert sw.read(folder/'checkpoint.json')==ck and digest(folder/'joint.pt')==ck['hash']
        metrics=run(make(stats,folder),V,params,VALID/ck['checkpoint'],f'VALIDATE {i:02}')
        q=dict(generation=i,metrics=metrics,steps=ck['steps'],checkpoint=ck['checkpoint'],hash=ck['hash'],fallback=False)
        reports.append(q)
        save(VALID/'validation.json',reports)
        print(f"VALIDATED {i:02} | {metrics['wins']}/256 | W6 {metrics['w6']}/256 | W9 {metrics['w9']}/256 | leader {max(reports,key=rank)['generation']}",flush=True)
    winner=max(reports,key=rank)
    save(VALID/'selected.json',dict(rule=RULE,selected=winner,mpc=info['mpc'],validation=digest(VALID/'validation.json')))
    lock=digest(VALID/'selected.json')
    folder=RUN/winner['checkpoint']
    assert digest(folder/'joint.pt')==winner['hash']
    final=run(make(stats,folder),T,params,VALID/'final','FINAL')
    assert digest(VALID/'selected.json')==lock
    save(VALID/'final.json',dict(generation=winner['generation'],selected_hash=lock,metrics=final,
        hash=winner['hash'],fallback=False))
    print(f"FINAL | {final['wins']}/1000 | W6 {final['w6']}/1000 | W9 {final['w9']}/1000 | wave {final['mean_wave']:.2f}")

if __name__=='__main__':main()
