"""KuaiRand-1K ranking under matched time splits and model selection."""
import sys
import json
import numpy as np
import torch
from torch import nn
from experiments.kr1k.p3h_data import OUT,STREAMS
from experiments.kr1k.p3e import fit,packs,config,WINDOWS,SEEDS,Rank
from experiments.kr1k.p3d import dates

LENGTHS=[n for _,n in STREAMS]
GRID=('flat','slow','cos','reg')
MODES=('matched','best','single')
BEHAVIOR=('no_click','no_like')
ABLATE=('no_boost','no_decode','one_query','no_mix','no_pool','reset','global_pool','deep')+BEHAVIOR


def data(w,s,tune):
    ds=dates(w,14)
    result=packs(w,s,tune)
    days=(ds[:-2],ds[-2:]) if tune else (ds,WINDOWS[w])
    for pack,part in zip(result[:2],days):
        arrays=[]
        for day in part:
            with np.load(OUT.parent/f'day_{day}_{s}.npz') as f:
                arrays.append(np.load(OUT/f'seq{day}.npy')[f['users']])
        seq=torch.as_tensor(np.concatenate(arrays),device=pack[0].device)
        torch.testing.assert_close(seq[:,:200,:2],pack[2],check_dtype=False)
        torch.testing.assert_close(seq[:,:200,2],pack[4],check_dtype=False)
        pack[2],pack[4]=seq[:,:,:2],seq[:,:,2]
    return result


class Multi(nn.Module):
    """Shared encoder per stream, distinguish behaviors by separate readout slots."""
    def __init__(self,k,mode):
        super().__init__()
        d=72 if k=='din' else 64
        self.mode=mode
        self.base=Rank(k,d,4,2)
        self.base.readout=nn.Identity()
        self.head=nn.Sequential(nn.LayerNorm(9*d),nn.Linear(9*d,2*d),nn.SiLU(),nn.Linear(2*d,1))

    def forward(self,u,i,h,x,t):
        reps=[]
        for j,(events,age) in enumerate(zip(h.split(LENGTHS,1),t.split(LENGTHS,1))):
            if j and self.mode=='single':
                reps.append(torch.zeros_like(reps[0]))
                continue
            z=self.base(u,i,events,x,age)
            reps.append(z*(events[:,:,0]!=0).any(1)[:,None,None])
        return self.head(torch.cat(reps,-1)).squeeze(-1)


def model(k,mode):
    if k in ('din','long'):
        return Multi(k,mode)
    from clipflow.ranking.fine.hyformer import HyFormer
    return HyFormer(mode)


def run(k,w,ablate=False,behavior=False):
    if not ablate:
        inner=data(w,42,True)
        for plan in GRID:
            fit(inner,w,42,k,plan,out=OUT,plans=GRID,length=sum(LENGTHS),model_factory=lambda key:model(key,plan))
        del inner
    plan,point=config(w,k,OUT,GRID)
    for s in SEEDS:
        outer=data(w,s,False)
        for mode in BEHAVIOR if behavior else ABLATE if ablate else MODES:
            policy=('flat',1.5) if mode=='matched' else (plan,point['fraction'])
            fit(outer,w,s,k,mode,out=OUT,plans=GRID,length=sum(LENGTHS),
                model_factory=lambda key:model(key,mode),policy=policy)


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.set_float32_matmul_precision('high')
    for w in sys.argv[2:] or ['april','may']:
        run(sys.argv[1].split('-')[0],w,'-' in sys.argv[1],sys.argv[1].endswith('-behavior'))
