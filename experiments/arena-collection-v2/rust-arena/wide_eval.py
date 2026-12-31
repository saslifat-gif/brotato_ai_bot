"""Final paired evaluation: earlier speed investment and wide survival arcs."""
from pathlib import Path
import time
from copy import deepcopy
import kite_eval as k
from kite_eval import e,g,pv,torch,sha,save,HERE

def pace(m):
    r=k.sustain(m)
    s=m.build.effective()
    target=min(78,8*m.wave)
    speed=s['speed']
    gap=target-speed
    for i,c in enumerate(m.cards):
        if not c:continue
        d=c['delta']
        if d['speed']:
            r[i]+=d['speed']*(52 if gap>14 else 29 if gap>0 else 5)
        if 5<=m.wave and not c['weapon']:
            if speed<65 and gap>5:
                r[i]-=d['number_of_enemies']*10
            if s['armor']<7:r[i]+=17*d['armor']
    if m.phase=='upgrade' and m.wave>=3 and gap>8 and m.paid<2:
        r[4]=max(r[4],min(160,90+2*gap)-4*m.fee)
    return r

def wide(m):
    k.settings(m)
    for w in (9,11,15,17):
        m.styles[w][:]=[2.8 if w!=17 else 1.5,3.8,26,8,1,.83]
    m.styles[20][:]=[0,4,18,7,1,.78]

def main():
    e.OUT=HERE/'runs/v4-wide-82630001'
    e.OUT.mkdir(exist_ok=False)
    e.TEST=82630001
    torch.manual_seed(e.TEST)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pins=g.run.check()
    config=g.read(k.j.BASE/'config.json')
    assert config['pins']==pins and config['arena']==sha(Path(g.lib._name))
    assert config['profile']==sha(HERE/'profile.json')
    candidate=HERE/'runs/v4-push-82410001/candidate'
    hashes=g.read(candidate/'training.json')['hashes']
    g.read_profile=g.read(HERE/'profile.json')['waves']
    m=g.move.Movement()
    models=[deepcopy(v) for v in (m.model,m.jepa,m.refiner)]+[pv.make_net(g.move.Shop().net)]
    special=tuple(deepcopy(v).cuda().eval().requires_grad_(False) for v in m.pursuit)
    e.load(models,candidate,hashes)
    for net in models:net.cuda().eval().requires_grad_(False)
    results={}
    print('\nFINAL PAIR | 64 unseen seeds | earlier speed + wider routes vs previous sustain')
    with g.planners(m,pins,12) as owners:
        for name,policy,style in [('wide',pace,wide),('sustain',k.sustain,k.settings)]:
            pv.scores=policy
            for w,s in m.styles.items():s[:]=g.move.style(w)
            style(m)
            save(e.OUT/(name+'-config.json'),dict(parent=hashes,arena=config['arena'],profile=config['profile'],
                pins=pins,prior=sha(Path(__file__)),styles={w:v.tolist() for w,v in m.styles.items()},
                test=[e.TEST,e.TEST+63],frozen17=True,fallback=False))
            _,results[name]=e.campaign(name,64,models,special,owners)
    assert g.run.check()==pins
    pairs=list(zip(results['sustain']['records'],results['wide']['records']))
    assert all(x['seed']==y['seed'] for x,y in pairs)
    gain=sum(not x['win'] and y['win'] for x,y in pairs)
    loss=sum(x['win'] and not y['win'] for x,y in pairs)
    result=dict(gain=gain,loss=loss,sustain=results['sustain']['clears'],wide=results['wide']['clears'],target=58,
                met=max(q['clears'] for q in results.values())>=58)
    save(e.OUT/'comparison.json',result)
    print('FINAL 1-20 |',result,'| offline only. Live model unchanged.')
if __name__=='__main__':main()
