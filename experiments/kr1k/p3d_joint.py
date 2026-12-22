"""Residual feature fusion, all branches trained end-to-end on the same lists."""
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F
from experiments.kr1k.p3d import train, pack, Ranker, Rank, TRAIN, SEEDS, RECIPES

class Joint(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in ('fixed','gate','blind','age')
        self.mode=mode
        # Keep the baseline's random initialization and shared head exactly.
        self.din=Ranker('no_prior',15)
        self.sequence=Rank('long',60,4,2)
        self.sequence.readout=nn.Identity()
        self.project=nn.Linear(180,48,bias=False)
        self.gate=nn.Linear(48+180,1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias,-2.)

    def forward(self,u,i,h,x,t,diagnose=False):
        d=self.din
        q=d.encode(i)
        z=d.activation(q,d.encode(h),h[...,0]!=0)
        base=d.body(torch.cat((d.person(u)[:,None].expand_as(q),q,z,F.pad(x,(3,0))),-1))
        # blind removes just the second branch's history. Non-history fields stay.
        seq=self.sequence(u,i,h if self.mode!='blind' else h*0,x,t if self.mode=='age' else t*0)
        strength=torch.sigmoid(self.gate(torch.cat([base,seq],-1)))
        if self.mode=='fixed':
            strength=torch.full_like(strength,1/(1+math.exp(2)))
        residual=strength*self.project(seq)
        fused=d.head(base+residual)[:,:,0]
        if diagnose:
            return fused,d.head(base)[:,:,0],strength.squeeze(-1)
        return fused


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.set_float32_matmul_precision('high')
    modes=sys.argv[2:] or ['gate','fixed','blind']
    for n in map(int,sys.argv[1].split(',')):
        for w in TRAIN:
            for seed in SEEDS:
                data=pack(w,seed,n)
                for mode in modes:
                    train(w,seed,n,mode,data,lambda:Joint(mode),RECIPES['din'])
