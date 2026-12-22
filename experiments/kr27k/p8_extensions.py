"""Score-level source residual and capacity-matched expert heads."""
import torch
from torch import nn

class Progressive(nn.Module):
    """Two extraction levels. Private experts never feed the other task directly."""
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.ModuleList([nn.Sequential(nn.Linear(80,80),nn.SiLU()) for _ in range(4)]) for _ in range(2)])
        self.gates=nn.ModuleList([nn.ModuleList([nn.Linear(80,3),nn.Linear(80,3)]+([nn.Linear(80,4)] if j==0 else [])) for j in range(2)])
        self.out=nn.Linear(80,80,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,z):
        streams=[z,z,z]
        for layer,gates in zip(self.layers,self.gates):
            v=[m(streams[j if j<2 else 2]) for j,m in enumerate(layer)]
            out=[]
            for j,g in enumerate(gates):
                w=g(streams[j]).softmax(-1)
                xs=v if j==2 else [v[j],v[2],v[3]]
                out.append((torch.stack(xs,-2)*w[...,None]).sum(-2))
            streams=out
        return [z+self.out(q) for q in streams]

class Extended(nn.Module):
    def __init__(self,base,cfg):
        super().__init__()
        self.head=base.head[-1]
        base.head=base.head[:-1]
        self.base=base
        self.source=cfg.get('source','off')
        self.task=cfg.get('task','off')
        if self.source!='off':
            self.route=nn.Linear(5,80,bias=False)
            nn.init.zeros_(self.route.weight)
        if self.task!='off':
            self.aux=nn.Linear(80,1)
            if self.task.startswith('ple'):
                self.progressive=Progressive()
            elif self.task!='shared':
                self.experts=nn.Linear(80,4*80)
                self.gates=nn.Linear(80,2*4)
                self.out=nn.Linear(80,80,bias=False)
                nn.init.zeros_(self.out.weight)

    def forward(self,u,i,h,x,t):
        return self.score(self.base(u,i,h,x,t),u,x)

    def score(self,z,u,x):
        if self.source!='off':
            fields=x[...,11:16]
            if self.source=='random_source':
                # Fixed user-specific permutation of only the residual's source labels.
                ix=(torch.arange(z.size(1),device=z.device)[None]*37+u[:,None].long())%z.size(1)
                fields=fields.gather(1,ix[...,None].expand_as(fields))
            g=self.route(fields)
            if self.source=='source_gate':
                z=z*(1+g.tanh())
            else:
                z=z+g
        a,b=z,z
        if self.task.startswith('ple'):
            a,b=self.progressive(z)
        elif self.task not in ('off','shared'):
            experts=torch.nn.functional.silu(self.experts(z)).unflatten(-1,(4,80))
            logits=self.gates(z).unflatten(-1,(2,4))
            if self.task in ('cgc','cgc_only'):
                # Single customized gate-control layer: two shared and one private per task.
                logits[...,0,3]=-torch.inf
                logits[...,1,2]=-torch.inf
            w=logits.softmax(-1)
            a,b=(self.out(w@experts)+z.unsqueeze(-2)).unbind(-2)
        main=self.head(a).squeeze(-1)
        if self.training and self.task!='off':
            return main,self.aux(b).squeeze(-1)
        return main

def extend(m,cfg):
    return Extended(m,cfg).cuda()
