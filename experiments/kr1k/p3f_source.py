"""Compare representation-level route ablations at frozen temporal hyperparameters."""
import sys
import numpy as np
import torch
from torch import nn
from experiments.kr1k.p3e import packs, fit, ROOT, Rank, WIDTH, SEEDS, WINDOWS
from experiments.kr1k.p3d import dates
from experiments.kr1k.p3f import GRID, OUT


def route(pool,base):
    # No exposure labels or subsequent user actions.
    return np.stack([~np.isin(row,ref) for row,ref in zip(pool,base)])


def source(days,s,users):
    arrays=[]
    off=0
    for d in days:
        with np.load(ROOT/f'day_{d}_{s}.npz') as a,np.load(f'runs/ch_{d}.npz') as b:
            np.testing.assert_array_equal(a['users'],b['users'])
            n=len(a['users'])
            np.testing.assert_array_equal(users[off:off+n],a['users'])
            new=route(a['pool'],b['base'])
            np.testing.assert_array_equal(new,a['new'])
            arrays.append(new)
            off+=n
    assert off==len(users)
    return np.concatenate(arrays)


class RouteContext(nn.Module):
    def __init__(self,layer,mode):
        super().__init__()
        self.layer=layer
        self.mode=mode
        self.delta=nn.Parameter(torch.zeros(layer.out_features,13 if mode!='flag' else 1))

    def forward(self,x):
        base=x[...,:12]
        flag=x[...,12:]
        extra=flag if self.mode=='flag' else torch.cat([flag,flag*base],-1)
        return self.layer(base)+nn.functional.linear(extra,self.delta)


def make(k,mode):
    m=Rank(k,WIDTH[k],4,2)
    m.context=RouteContext(m.context,mode)
    return m


def run(w,k,s):
    data=packs(w,s,False)
    fields=[]
    for a,days in zip(data[:2],(dates(w,14),WINDOWS[w])):
        fields.append((a[3],source(days,s,a[0].cpu().numpy())))
    for mode in ('flag','cross','shuffle'):
        rng=np.random.default_rng(s+123)
        for a,(x,flags) in zip(data[:2],fields):
            f=rng.permuted(flags,axis=1) if mode=='shuffle' else flags
            a[3]=torch.cat([x,torch.as_tensor(f,device=x.device,dtype=x.dtype).unsqueeze(-1)],-1)
        fit(data,w,s,k,mode,out=OUT,plans=GRID,length=200,model_factory=lambda model:make(model,mode))


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision('high')
    for w in sys.argv[2:]:
        for s in SEEDS:
            run(w,sys.argv[1],s)
