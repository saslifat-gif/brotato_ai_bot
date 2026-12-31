"""One isolated multi-task pilot: supervised transfer then student rollouts."""
from arena_mtl import *
from collect import DATA
from math import comb
import torch.nn.functional as F
TASKS=['direction','damage','kills','pickup','shop','survival']
def losses(net,a,b):
    x,target,act,events=a
    offers,mask,y,alive,_=b
    cost,harm,kills,pick=net.combat(x)
    rank,survival=net.offers(offers,mask)
    def center(z):return z-z.mean(1,keepdim=True)
    def selected(z):return z.gather(1,act[:,None]).squeeze(1)
    # Target raw costs BEFORE reactive steering. Do not double-apply the guard.
    direction=F.smooth_l1_loss(center(cost),center(target),beta=.2)
    loss=torch.stack([direction,
         F.binary_cross_entropy_with_logits(selected(harm),(events[:,0]>0).float()),
         F.mse_loss(selected(kills).sigmoid(),(events[:,1]/10).clamp_max(1)),
         F.mse_loss(selected(pick).sigmoid(),(events[:,2]/10).clamp_max(1)),
         F.cross_entropy(rank,y),
         F.binary_cross_entropy_with_logits(survival,alive)])
    weights=loss.new_tensor([2.,.45,.6,.6,.4,.16])
    return loss,loss@weights

def gradient_check(net,loss):
    shared=list(net.backbone.parameters())
    result={}
    for name,z in zip(TASKS,loss):
        grad=torch.autograd.grad(z,shared,retain_graph=True)
        result[name]=float(torch.stack([v.square().sum() for v in grad]).sum().sqrt())
    assert all(math.isfinite(v) and v>0 for v in result.values()),result
    return result

def slices(a,idx):
    return [v.index_select(0,idx) for v in a]

@torch.no_grad()
def report(net,sets):
    a,b=sets
    hits=[];matches=[]
    for x,target,act,outcomes in zip(*(s.split(1024) for s in a)):
        cost,harm,kills,loot=net.combat(x)
        def p(y):return y.sigmoid().gather(1,act[:,None]).squeeze(1)
        def center(y):return y-y.mean(1,keepdim=True)
        hits.append(torch.stack([(center(cost)-center(target)).abs().mean(1),
                 (p(harm)-(outcomes[:,0]>0).float()).square(),
                 (10*p(kills)-outcomes[:,1].clamp_max(10)).abs(),
                 (10*p(loot)-outcomes[:,2].clamp_max(10)).abs()],1))
    for x,mask,y,alive,_ in zip(*(s.split(256) for s in b)):
        logits,survive=net.offers(x,mask)
        matches.append(torch.stack([(logits.argmax(1)==y).float(),(survive.sigmoid()-alive).square()],1))
    return dict(zip(['cost_mae','harm_brier','kills_mae_capped','pickup_mae_capped','shop_accuracy','survival_brier'],
             torch.cat([torch.cat(hits).mean(0),torch.cat(matches).mean(0)]).tolist()))

def optimize(net,opt,data,epochs,label):
    a,b=data
    nm,ns=len(a[0]),len(b[0])
    if label=='student':
        # On-policy proximal target: preserve the student's pre-update costs.
        # Credit favorable observed actions in proportion to near-term results.
        x,prev,act,ev=a
        credit=(.08*ev[:,1].clamp_max(6)+.05*ev[:,2].clamp_max(6)-.75*(ev[:,0]>0).float()).clamp(-.75,.5)
        a=[x,prev.scatter_add(1,act[:,None],-credit[:,None]),act,ev]
    logs=[];grad=None
    for epoch in range(epochs):
        groups=torch.randperm(nm,device='cuda').split(512)
        assert ns>=len(groups)
        for i,jj in zip(groups,torch.randperm(ns,device='cuda').tensor_split(len(groups))):
            opt.zero_grad(set_to_none=True)
            loss,objective=losses(net,slices(a,i),slices(b,jj))
            if grad is None:
                grad=gradient_check(net,loss)
                print(label,'per-task shared gradient norms',grad,flush=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            logs.append(loss.detach())
        print(label,epoch+1,dict(zip(TASKS,[round(x,5) for x in torch.stack(logs[-len(groups):]).mean(0).tolist()])),flush=True)
    return dict(moves=nm,shops=ns,epochs=epochs,updates=len(logs),grad=grad,loss=torch.stack(logs).mean(0).tolist())

def snapshot(net):
    return {k:v.cpu().clone() for k,v in net.state_dict().items()}

def train():
    init()
    data=r.read(DATA/'complete.json')
    assert data['source']==SHA and all(sha(D/k)==v for k,v in data['pins'].items())
    def load(key,start,n):
        path=DATA/(key+'.pt')
        assert data[key]['sha']==sha(path) and data[key]['seeds']==list(range(start,start+n))
        return [[t.cuda() for t in group] for group in r.weights(path)]
    fit=load('fit',TRAIN,96);hold=load('hold',HOLD,16)
    RUN.mkdir(exist_ok=False)
    net=Network().eval().cuda()
    initial=snapshot(net)
    manifest=dict(params=net.counts(),parent=SHA,pins=pins(),data_collector=sha(D/'collect.py'),mpc=False,fallback=False,teacher=data,
       teacher_info=sha(DATA/'complete.json'),collector='rush',shop='merge',train=ON,validation=VAL,test=TEST,
       tasks=TASKS,optimizer='AdamW',pretrain_epochs=6,student_epochs=2,student_campaigns=64,
       method='distill centered direction cost; action-conditioned 1s outcomes; masked shop CE and next-wave survival')
    r.save(RUN/'manifest.json',manifest)
    print('SICK D5 | ONE LARGE SHARED BACKBONE | SIX TASKS | no MPC |',manifest['params'],flush=True)
    print('Frozen teacher examples, excluded from student active decisions:',data['fit']['metrics']['policy_calls'])
    start=time.monotonic()
    opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.005)
    before=report(net,hold)
    pre=optimize(net,opt,fit,6,'distill')
    del fit
    if (RUN/'STOP').exists():return
    e=Engine(64)
    try:
        transfer(e.parts,{'network':snapshot(net)})
        ids=list(range(ON,ON+64))
        # Stop on completed D5 episodes, not the legacy 10M progress display.
        games=e.play(ids,'STUDENT',True,until=21)
        assert all(g.outcome in ('death','boss_clear','timer_clear') and len(g.log)<=20 for g in games)
        rows=[record(g) for g in games];stats=metrics(rows)
        assert stats['policy_calls']==e.count() and not e.override
        active=arrays(games)
        max_delta=float(e.max_delta)
    finally:e.close()
    dest=RUN/'batch-01';dest.mkdir()
    r.save(dest/'episodes.json',rows)
    with torch.no_grad():
        x,prev=active[0][:2]
        err=float((net.cost(x[:512])-prev[:512]).abs().max())
        assert err<.003,err
    for group in opt.param_groups:group['lr']=5e-5
    learn=optimize(net,opt,active,2,'student')
    after=report(net,hold)
    r.save(RUN/'diagnostic.json',dict(before=before,after=after))
    print('Held-out teacher trajectories before/after',before,after,flush=True)
    weights=snapshot(net)
    delta={name:math.sqrt(sum(float((weights[k]-initial[k]).square().sum()) for k in weights if k.startswith(name+'.'))) for name,_ in net.named_children()}
    assert all(math.isfinite(v) and v>0 for v in delta.values())
    torch.save(dict(network=weights),dest/'joint.pt')
    torch.save(dict(optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),dest/'optimizer.pt')
    restored=r.weights(dest/'joint.pt')['network']
    assert all(torch.equal(t,restored[k]) for k,t in weights.items())
    ck=dict(batch=1,checkpoint=dest.name,steps=stats['policy_calls'],campaigns=len(rows),wins=stats['wins'],shop_calls=stats['shop_calls'],
         samples=learn['moves'],shop_samples=learn['shops'],updates=pre['updates']+learn['updates'],distillation=pre,train=learn,
         calls=dict(combat_backbone=stats['policy_calls'],shop_backbone=stats['shop_calls']),metrics=stats,delta=delta,
         seeds=ids,hash=sha(dest/'joint.pt'),optimizer_hash=sha(dest/'optimizer.pt'),elapsed=time.monotonic()-start,
         mpc=False,fallback=False,max_delta=max_delta,replay=err)
    assert pins()==manifest['pins']
    r.save(dest/'checkpoint.json',ck)
    r.save(RUN/'training.json',[ck])
    print('CHECKPOINT',ck['hash'],'| updates',ck['updates'],'| student steps',ck['steps'],'| student training clears',stats['wins'],'/64 | W11',stats['w11'],'W17',stats['w17'],flush=True)

def paired():
    ids=list(range(PAIR,PAIR+64))
    ck,=r.read(RUN/'training.json')
    path=RUN/'batch-01/joint.pt'
    assert sha(path)==ck['hash']
    out=RUN/'paired';out.mkdir()
    arms=[]
    for key in ('parent','large'):
        if (RUN/'STOP').exists():return
        e=Engine(64,student=key=='large')
        try:
            if e.student:transfer(e.parts,r.weights(path))
            rows=[record(g) for g in e.play(ids,'PAIRED '+key,False)]
            assert [x['seed'] for x in rows]==ids and not e.override
            q=metrics(rows)
            assert e.count()==q['policy_calls']
            r.save(out/(key+'.json'),rows);arms.append(rows)
            print('PAIRED',key,q,flush=True)
        finally:e.close()
    summary=dict(parent=metrics(arms[0]),large=metrics(arms[1]),mpc=False,fallback=False,optimizer_updates=0,checkpoint=ck['hash'])
    for key,fn in [('wins',lambda x:x['outcome']!='death'),('w11',lambda x:x['wave']>11),('w17',lambda x:x['wave']>17)]:
        plus=sum(fn(b) and not fn(a) for a,b in zip(*arms))
        minus=sum(fn(a) and not fn(b) for a,b in zip(*arms))
        n=plus+minus
        summary[key]=dict(gained=plus,lost=minus,p=min(1.,2*sum(comb(n,i) for i in range(min(plus,minus)+1))/2**n))
    r.save(out/'summary.json',summary)
    print('PAIRED COMPLETE',summary['wins'],'| no deployment',flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['--pilot']
    train()
    if (RUN/'training.json').exists():paired()
