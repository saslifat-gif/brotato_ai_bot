"""Fit two contact predictors on counterfactual branches, compare frozen policies."""
from run import *
import torch
from torch import nn
torch.set_num_threads(4)
sizes={'small':(64,64,32),'large':(1024,1024,256)}
def model(name):
    u,v,z=sizes[name]
    return nn.Sequential(nn.Linear(216,u),nn.ReLU(),nn.Linear(u,v),nn.ReLU(),nn.Linear(v,z),nn.ReLU(),nn.Linear(z,9))
def fit():
    a,b=[np.load('train%d.npz'%w) for w in [18,20]]
    x=torch.from_numpy(np.concatenate([a['x'],b['x']]))
    y=torch.from_numpy(np.concatenate([a['y'],b['y']]))
    # Label is one for contact next tick, decreasing linearly to 0.5 in six ticks.
    target=(y>0).float()*(1.1-.1*y)
    for name in sizes:
        torch.manual_seed(47)
        net=model(name)
        print(name,'params',sum(p.numel() for p in net.parameters()),flush=True)
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        epochs=12
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
        gen=torch.Generator().manual_seed(2026)
        for epoch in range(epochs):
            losses=[];start=time.time()
            for idx in torch.randperm(len(x),generator=gen).split(512):
                loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx]),target[idx])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                losses.append(loss.item())
            sched.step()
            print(name,epoch+1,round(np.mean(losses),5),round(time.time()-start,2),flush=True)
        torch.save(net.state_dict(),name+'.pt')
def load(name):
    if name=='base':return None
    net=model(name)
    net.load_state_dict(torch.load(name+'.pt',map_location='cpu',weights_only=True));net.eval()
    @torch.inference_mode()
    def penalty(x):
        return (12*net(torch.from_numpy(x)).sigmoid()).numpy()
    return penalty
def evaluate():
    out=[]
    for name in ('base','small','large'):
        net=load(name)
        for w,example in [(18,181),(20,183)]:
            start=time.time()
            m=run(w,4000,256,net)
            assert np.isfinite(m).all()
            print(name,w,m.mean(0),time.time()-start,flush=True)
            for i,row in enumerate(m):out.append([name,w,4000+i,*map(int,row)])
            demo=run(w,example,1,net,record=name+str(w)+'.json')
            print('demo',name,w,demo,flush=True)
    with open('evaluation.csv','w') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow(['policy','wave','seed',*fields]);wr.writerows(out)
if __name__=='__main__':
    if 'eval' not in sys.argv:fit()
    evaluate()
