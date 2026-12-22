"""Training labels only. Never pass future exposures to the serving model."""
import numpy as np
import torch
from torch.nn import functional as F
from experiments.kr1k.channels import read, midnight, MS
from experiments.kr1k.p3d import dates, TRAIN, SEEDS, ROOT, DEST, pack, train, Rank, RECIPES


def build():
    events,_=read()
    for day in sorted(set(sum((dates(w,14) for w in TRAIN),[]))):
        cutoff=midnight(day)
        rows=events[events.time_ms.between(cutoff,cutoff+MS-1)]
        stride=1+int(events.video_id.max())
        pairs=rows.user_id.to_numpy(dtype=np.int64)*stride+rows.video_id.to_numpy()
        positives=pairs[rows.long_view.to_numpy()==1]
        for seed in SEEDS:
            with np.load(ROOT/f'day_{day}_{seed}.npz') as f:
                ids=f['users'].astype(np.int64)[:,None]*stride+f['pool']
                y=f['y'][:,:,0]>0
            np.testing.assert_array_equal(y,np.isin(ids,positives))
            # A repeated impression is positive if any long view occurred.
            np.save(DEST/f'exp_{day}_{seed}.npy',np.isin(ids,pairs)&~y)
        print('exposure',day,flush=True)


def pair(z,y,mask,hard,gen=None):
    # One negative per eligible list; average over all positives on that list.
    sel=z.detach() if hard else torch.rand(z.shape,device=z.device,generator=gen)
    idx=sel.masked_fill(~mask,-torch.inf).argmax(1,keepdim=True)
    eligible=mask.any(1)&(y.sum(1)>0)
    term=(F.softplus(z.gather(1,idx)-z)*y).sum(1)/y.sum(1).clamp_min(1)
    return (term*eligible).sum()/eligible.sum().clamp_min(1)


class Aux:
    def __init__(self,w,s,y,hard):
        self.mask=torch.from_numpy(np.concatenate([np.load(DEST/f'exp_{d}_{s}.npy') for d in dates(w,14)])).cuda()
        assert not (self.mask&(y>0)).any()
        self.gen=torch.Generator(device='cuda').manual_seed(s)
        self.hard=hard
        self.audit=dict(eligible=int((self.mask.any(1)&(y.sum(1)>0)).sum()),
                        choice=int(((self.mask.sum(1)>1)&(y.sum(1)>0)).sum()),negative=int(self.mask.sum()))
    def __call__(self,z,y,ix):
        return pair(z,y,self.mask[ix],self.hard,self.gen)


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_float32_matmul_precision('high')
    build()
    for w in TRAIN:
        for s in SEEDS:
            data=pack(w,s,14)
            for k in ('uniform','hard'):
                train(w,s,14,k,data,lambda:Rank('long',60,4,2),RECIPES['long'],
                      Aux(w,s,data[0][-1],k=='hard'))
