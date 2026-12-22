"""Small candidate-list rankers. All take the exact same input pack."""
import torch
from torch import nn
from torch.nn import functional as F


class Activation(nn.Module):
    """DIN local activation with an unnormalized score per target-history pair."""
    def __init__(self,width):
        super().__init__()
        self.w = nn.Linear(width*4,12)
        self.v = nn.Sequential(nn.SiLU(),nn.Linear(12,1))

    def forward(self,item,hist,mask):
        # Expand only hidden scores; equivalent to linear([q,k,q-k,q*k]).
        q,k,d,p = self.w.weight.chunk(4,1)
        left = F.linear(item,q+d,self.w.bias).unsqueeze(2)
        right = F.linear(hist,k-d).unsqueeze(1)
        pair = F.linear(item.unsqueeze(2)*hist.unsqueeze(1),p)
        weight = self.v(left+right+pair).squeeze(-1)*mask[:,None,:]
        return weight@hist


class Extract(nn.Module):
    """One progressive extraction level with task-specific and shared experts."""
    def __init__(self,n,final):
        super().__init__()
        self.final = final
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(n,24),nn.SiLU()) for _ in range(5))
        self.gates = nn.ModuleList(nn.Linear(n,3) for _ in range(3))
        if not final:
            self.shared_gate = nn.Linear(n,5)

    def forward(self,paths):
        experts = [layer(paths[min(i,3)]) for i,layer in enumerate(self.experts)]
        def mix(logits,parts):
            return (logits.softmax(-1).unsqueeze(-1)*torch.stack(parts,-2)).sum(-2)
        outs = [mix(g(paths[i]),[experts[i],*experts[3:]]) for i,g in enumerate(self.gates)]
        if not self.final:
            outs.append(mix(self.shared_gate(paths[-1]),experts))
        return outs


class Head(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind=="mmoe":
            self.experts = nn.Sequential(nn.Linear(48,4*24),nn.SiLU())
            self.gates = nn.Linear(48,12)
        elif kind=="ple":
            self.levels = nn.Sequential(Extract(48,False),Extract(24,True))
        else:
            self.shared = nn.Sequential(nn.Linear(48,24),nn.SiLU())
        self.outputs = nn.ModuleList(nn.Linear(24,1) for _ in range(3))

    def forward(self,x):
        if self.kind=="mmoe":
            e = self.experts(x).unflatten(-1,(4,24))
            g = self.gates(x).unflatten(-1,(3,4)).softmax(-1)
            paths = (g@e).unbind(-2)
        elif self.kind=="ple":
            paths = self.levels([x]*4)
        else:
            paths = [self.shared(x)]*3
        return torch.cat([layer(t) for layer,t in zip(self.outputs,paths)],-1)


class Ranker(nn.Module):
    def __init__(self,mode,width):
        super().__init__()
        self.drop_prior = mode.endswith("_noprior")
        mode = mode.removesuffix("_noprior")
        self.mode = mode
        self.tag = nn.Embedding(128,6,padding_idx=0)
        self.bucket = nn.Embedding(10,2,padding_idx=0)
        self.person = nn.Embedding(1000,8)
        self.activation = Activation(8)
        self.body = nn.Sequential(nn.Linear(24+width,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.head = Head(mode)
        if mode=="onetrans":
            from clipflow.ranking.fine.transformer import Unified
            self.unified = Unified(width)
        if mode in ("longer","hstu"):
            from clipflow.ranking.fine.sequence import Longer,HSTU
            self.unified = (Longer if mode=="longer" else HSTU)(width)

    def encode(self,x):
        return torch.cat([self.tag(x[...,0]),self.bucket(x[...,1])],-1)

    def forward(self,users,items,history,dense):
        if self.drop_prior:
            dense = dense.clone()
            dense[...,:3] = 0
        q,h = self.encode(items),self.encode(history)
        mask = history[...,0]!=0
        user = self.person(users)
        if self.mode in ("onetrans","longer","hstu"):
            x = self.unified(user,q,h,mask,dense)
        else:
            if self.mode=="lite":
                dense = torch.zeros_like(dense)
            if self.mode in ("no_prior","no_time","no_match","no_tower"):
                absent = {"no_prior":[0,1,2],"no_time":list(range(3,10)),
                          "no_match":[10,11],"no_tower":[13,14]}[self.mode]
                dense = dense.clone()
                dense[...,absent] = 0
            if self.mode=="mean":
                pooled = h.sum(1,keepdim=True)/mask.sum(1)[:,None,None].clamp_min(1)
                pooled = pooled.expand_as(q)
            else:
                pooled = self.activation(q,h,mask)
            x = self.body(torch.cat([user[:,None,:].expand_as(q),q,pooled,dense],-1))
        return self.head(x)


def list_loss(logits,labels,multi):
    """List cross entropy over observed gains. Skip empty task/query pairs."""
    mass = labels.sum(1)
    ce = -(labels*logits.log_softmax(1)).sum(1)/mass.clamp_min(1)
    losses = ce.sum(0)/(mass>0).sum(0).clamp_min(1)
    return losses[0]+(.2*losses[1]+.1*losses[2] if multi else 0)
