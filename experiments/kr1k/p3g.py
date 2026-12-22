"""Loss-only ablation on the frozen P3e LONGER-200 recipe."""
import sys
import torch
from torch.nn import functional as F
from experiments.kr1k.p3e import packs,fit,config,ROOT,SEEDS
from experiments.kr1k.p3d import loss

OUT=ROOT/'g'
ARMS=('ce','ranknet','lambda','blend20','blend50','boundary','boundary20')


def weights(z,y,kind,k=10):
    pos=y>0
    pairs=pos.unsqueeze(2)&~pos.unsqueeze(1)
    if kind=='ranknet':
        return pairs.float()
    ranks=z.detach().argsort(dim=1,descending=True,stable=True).argsort(dim=1)
    top=(ranks<k).float()
    if kind.startswith('boundary'):
        gain=top
    else:
        gain=top/torch.log2(2+ranks.float())
    return pairs*(gain.unsqueeze(2)-gain.unsqueeze(1)).abs()


def objective(z,y,kind):
    if kind=='ce':
        return loss(z,y)
    w=weights(z,y,kind)
    # Normalize per list. The constant IDCG factor cancels in the ratio.
    mass=w.sum((1,2))
    penalties=F.softplus(z.unsqueeze(1)-z.unsqueeze(2))
    pair=((w*penalties).sum((1,2))/mass.clamp_min(1e-8)).sum()/(mass>0).sum().clamp_min(1)
    alpha={'blend20':.2,'blend50':.5,'boundary20':.2}.get(kind,1.)
    return pair if alpha==1 else (1-alpha)*loss(z,y)+alpha*pair


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision('high')
    OUT.mkdir(exist_ok=True)
    for w in sys.argv[1:]:
        plan,point=config(w,'long')
        for s in SEEDS:
            data=packs(w,s,False)
            for arm in ARMS:
                fit(data,w,s,'long',arm,out=OUT,length=200,policy=(plan,point['fraction']),
                    objective=lambda z,y:objective(z,y,arm))
