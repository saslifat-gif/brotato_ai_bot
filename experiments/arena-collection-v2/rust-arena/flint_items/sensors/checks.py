"""Offline integration checks; no learning, game connection or held-out selection."""
import copy
from features import *
from replay import Packets
from types import SimpleNamespace

def check_model():
    x,y,t=load_data()
    net,shop=loader(tx.load_policy(True)[1])
    ix,actions=support(len(x))
    assert not any(z.requires_grad for z in net.parameters())
    assert net.keys.shape==(68,4096)
    inp=tx.inputs(x[:48]);ctx=x[:48,1370:]
    raw=net.query(*inp,ctx)
    changes={}
    for col,k in enumerate(FIELDS):
        extra=ctx.clone()
        extra[:,col]+=.25
        changes[k]=float((net.query(*inp,extra)-raw).abs().max())
    assert min(changes.values())>0
    p0=net(*inp,ctx)
    c=ctx.clone();c[:,0]=1-c[:,0]
    assert (p0-net(*inp,c)).abs().max()>1e-5
    assert torch.isfinite(net(*inp,c)).all()
    # Perturb a throwaway model, verify a stale read fails, and exercise the
    # optimizer post-hook without training or changing a saved checkpoint.
    clone=copy.deepcopy(net)
    clone._fresh=clone.versions()
    hook=[]
    fake=SimpleNamespace(register_step_post_hook=lambda cb:hook.append(cb))
    net.bind_optimizer(fake,clone)
    old=net.keys.clone()
    net.encoder.local.head[-1].bias.add_(.25)
    try:net(*inp,ctx)
    except RuntimeError as e:assert 'Stale' in str(e)
    else:raise AssertionError('stale memory accepted')
    hook[0](None,(),{})
    assert not torch.equal(net.keys,old)
    assert torch.equal(net.keys,clone.keys)
    q=net.query(*tx.inputs(x[ix][:128]),x[ix][:128,1370:])
    assert torch.allclose(q[torch.arange(128),actions[:128]],clone.keys[:,:128].T,atol=.0001)
    assert torch.equal(net(*inp,ctx),clone(*inp,ctx))
    keys=runner.shop.KEYS
    examples=torch.zeros(3,100)
    for k,values in [('attack_speed',[160,260,492]),('melee_damage',[48,65,100])]:
        j=keys.index(k)
        examples[:,j]=torch.tensor(values)/runner.shop.SCALE[j]
        assert torch.all(torch.diff(shop.normalize(examples)[:,j])>0)
    assert torch.isfinite(shop.normalize(t)).all()
    return dict(sensor_changes=changes,stale_blocked=True,refreshed=True,
        simulated_warning_entries=int((x[:,:216:4]>0).sum()),training_states=len(x),tokens=len(t))

def routing():
    # Synthetic packets reuse the exact C++ route correction from arena and replay.
    a=Packets()
    player={'health':4,'max_health':10,'position':dict(x=600,y=600),'velocity':dict(x=0,y=0)}
    state=dict(player=player,wave=dict(number=1,duration=20,time_left=19),counters=dict(materials=30,roster_count=0),
        arena=dict(width=2000,height=1500),combat=dict(move_speed=450,dodge=.3,armor=1,attack_speed=22,
        weapons=[dict(damage=22,range=180,cooldown_seconds=.1,ready=False)]),enemies=[],projectiles=[],attack_indicators=[],
        pickups=[dict(category='healing',position=dict(x=810,y=600))])
    def choice():
        row,_,_=a.encode(state,0,dict(lifesteal=2))
        s=row[1370:]
        return lib.revise_live(3,s.ctypes.data),s
    act,s=choice()
    assert act==4 and s[22]==1 and s[21]==0
    player['health']=10
    assert choice()[0]==3
    state['pickups'][0]['category']='crate'
    assert choice()[0]==4
    state['enemies']=[dict(position=dict(x=740,y=600),velocity=dict(x=-950,y=0),health=100,
                      contact_damage=9,radius=20,is_charging=True)]
    state['counters']['roster_count']=1
    act,s=choice()
    assert s[18]==1 and s[19]==100 and s[20]==9 and act!=4
    return dict(fruit=True,crate=True,charge_guard=True)

@torch.no_grad()
def main():
    r=check_model()
    assert r['simulated_warning_entries']>0
    r.update(routing())
    seeds=list(range(CHECK,CHECK+16))
    with session(16,loader) as e:
        active=[p.game(s,p.DEFAULT) for s in seeds]
        counts=[]
        for w in range(1,7):
            if not active:break
            rows,_=e.combat(active,w)
            for game,row in zip(active,rows):
                game.log.append(dict(tiers=[t+1 for _,t in game.build.weapons],
                    **{k:int(row[k]) for k in ['ticks','income','bonus','kills','damage']}))
                g.f.r.finish_wave(game,row)
            active=[v for v in active if v.phase!='done']
            g.f.r.menus(e,active)
            counts.append(len(active))
        assert len(counts)==6
        r.update(openings=seeds,clears=counts,max_delta=float(e.max_delta),
            smoke_calls=sum(e.sizes),fallback=False,script=digest(Path(__file__)))
    save(OUT/'checks.json',r)
    print({k:v for k,v in r.items() if k not in ('sensor_changes','openings')})
if __name__=='__main__':main()
