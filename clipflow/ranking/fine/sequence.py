"""Small-scale adaptations of LONGER and HSTU mechanisms, not official checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F
from clipflow.ranking.fine.transformer import Unified


class Longer(Unified):
    """Shared projections, global user/video/context queries plus recent 20.
    At length 50 we omit patch merging, long-context engineering and time gaps.
    """
    def __init__(self,width):
        super().__init__(width)
        for block in (self.first,self.second):
            for layer in (block.qkv,block.proj,block.ff):
                layer.fields = nn.ModuleList([layer.events]*3)

    def forward(self,user,item,history,valid,dense):
        # Reversing the full global-first reverse-time layout produces a lower
        # triangular attention mask on chronological histories followed by globals.
        fields = torch.stack([self.user(user)[:,None].expand(-1,item.shape[1],-1),
                             self.video(item),self.context(dense)],2)
        h = (self.history(history)+self.position.weight).flip(1)
        h,x,mask = self.first(h,fields,valid.flip(1),20)
        _,x,_ = self.second(h,x,mask,0)
        return self.output(x.flatten(2))


class Transduction(nn.Module):
    """SiLU affinity, relative position bias, normalized aggregation and U gate."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(12),nn.Linear(12,48),nn.SiLU())
        self.bias = nn.Parameter(torch.zeros(51))
        self.norm = nn.LayerNorm(12)
        self.out = nn.Linear(12,12)

    def forward(self,h,target,valid,final):
        n = h.size(1)
        u,v,q,k = self.projection(h).chunk(4,-1)
        a,b,c,d = self.projection(target).chunk(4,-1)
        ids = torch.arange(n,device=h.device)
        score = F.silu(c@k.transpose(1,2)+self.bias[n-ids])*valid[:,None,:]
        # Each target has its own self interaction. No access to other candidates.
        own = F.silu((c*d).sum(-1,keepdim=True)+self.bias[0])
        target = target+self.out(a*self.norm((score@v+own*b)/(n+1)))
        if not final:
            gap = ids[:,None]-ids[None,:]
            score = F.silu(q@k.transpose(1,2)+self.bias[gap.clamp_min(0)])
            score = score*((gap>=0)&valid[:,None,:])
            h = h+self.out(u*self.norm((score@v)/(n+1)))
        return h,target


class HSTU(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.events = nn.Linear(8,12)
        self.query = nn.Linear(16+width,12)
        self.layers = nn.ModuleList([Transduction(),Transduction()])
        self.output = nn.Sequential(nn.LayerNorm(12),nn.Linear(12,48),nn.SiLU())

    def forward(self,user,item,history,valid,dense):
        h = self.events(history.flip(1))
        x = self.query(torch.cat([user[:,None].expand_as(item),item,dense],-1))
        for i,layer in enumerate(self.layers):
            h,x = layer(h,x,valid.flip(1),i==1)
        return self.output(x)
