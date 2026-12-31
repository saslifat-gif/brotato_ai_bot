"""One shared latent backbone. Inputs never include recorded future outcomes."""
import torch
from torch import nn
import torch.nn.functional as F

D=384
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.path=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,448),nn.SiLU(),nn.Linear(448,D))
    def forward(self,x):
        return x+self.path(x)

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame=nn.Sequential(nn.Linear(216,96),nn.LayerNorm(96),nn.SiLU())
        self.combat_input=nn.Sequential(nn.Linear(6*96+74,D),nn.LayerNorm(D))
        self.backbone=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(D))
        def head():
            return nn.Sequential(nn.Linear(D,80),nn.SiLU(),nn.Linear(80,9))
        self.direction=head()
        self.harm=head()
        self.kills=head()
        self.material=head()
        self.shop_input=nn.Sequential(nn.Linear(100,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,D),nn.LayerNorm(D))
        self.shop_attention=nn.Sequential(nn.Linear(D,224),nn.LayerNorm(224))
        self.shop_blocks=nn.ModuleList([nn.TransformerEncoderLayer(224,7,416,dropout=0,batch_first=True,
                                                norm_first=True,activation='gelu') for _ in range(2)])
        self.shop_rank=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,96),nn.SiLU(),nn.Linear(96,1))
        self.shop_survive=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,64),nn.SiLU(),nn.Linear(64,1))
    def counts(self):
        n={k:sum(p.numel() for p in mod.parameters()) for k,mod in self.named_children()}
        n['shop']=sum(v for k,v in n.items() if k.startswith('shop_'))
        n['combat_with_shared']=sum(v for k,v in n.items() if not k.startswith('shop'))
        n['total']=sum(p.numel() for p in self.parameters())
        assert n['combat_with_shared']<=1536521 and n['shop']<=1000000
        assert n['total']==n['combat_with_shared']+n['shop']<=2536521
        return n
    def combat(self,x):
        frames=self.frame(x[:,:1296].reshape(-1,6,216).asinh())
        z=self.backbone(self.combat_input(torch.cat([frames.flatten(1),x[:,1296:].asinh()],1)))
        return self.direction(z),self.harm(z),self.kills(z),self.material(z)
    def cost(self,x):
        logits,harm,kills,loot=self.combat(x)
        # Observational estimates, not counterfactual simulations. Cap influence.
        cost=logits+0.65*harm.sigmoid()-.15*kills.sigmoid()-.20*loot.sigmoid()
        return cost-cost.mean(1,keepdim=True)
    def offers(self,x,mask):
        z=self.shop_attention(self.backbone(self.shop_input(x.asinh())))
        for module in self.shop_blocks:z=module(z,src_key_padding_mask=mask)
        rank=self.shop_rank(z).squeeze(-1).masked_fill(mask,-1e4)
        ctx=z.masked_fill(mask[:,:,None],0).sum(1)/(~mask).sum(1,keepdim=True).clamp_min(1)
        return rank,self.shop_survive(ctx).squeeze(-1)
    def shop(self,x,mask):
        return self.offers(x,mask)[0]
