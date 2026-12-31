"""Search legal policy settings in the frozen v1.1 Loud SMG campaign."""
import sys,time,statistics,math,json
from collections import Counter,defaultdict
from batch import Batch,torch,r,np,finish_wave
from pathlib import Path
from prior import rank
D=r.CODE
def menus(engine,games):
    pending=[g for g in games if g.phase not in ('done','combat')]
    while pending:
        x=np.zeros((len(pending),6,100),'f');mask=np.ones((len(pending),6),bool)
        options=[]
        for i,g in enumerate(pending):
            ids,features=r.offers(g.menu)
            options.append(ids)
            x[i,:len(ids)]=features;mask[i,:len(ids)]=False
        output=np.zeros((len(pending),6),'f')
        for name in dict.fromkeys(g.kind for g in pending):
            j=[i for i,g in enumerate(pending) if g.kind==name]
            output[j]=engine.shops[name](torch.from_numpy(x[j]).cuda(),torch.from_numpy(mask[j]).cuda()).cpu().numpy()
        assert np.isfinite(output).all()
        for i,g in enumerate(pending):
            m=g.menu;ids=options[i]
            if g.build_style!='original' and m.phase=='upgrade' and m.mask()[4] and m.paid<4:
                ids=ids+[4];output[i,len(ids)-1]=0
            choice=rank(m,ids,output[i],g.build_style)
            if g.trades is not None and choice in options[i] and len(options[i])>1:
                g.trades.append((torch.from_numpy(x[i].copy()),torch.from_numpy(mask[i].copy()),ids.index(choice),m.wave))
            assert g.step(choice)==0
        pending=[g for g in pending if g.phase not in ('combat','done')]
