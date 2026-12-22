"""Feedback tokens under the frozen P3h training policy."""
import sys
import numpy as np
import torch
from torch import nn
from experiments.kr1k.p3h import data,fit,config,GRID,SEEDS,WINDOWS,dates
from clipflow.ranking.fine.hyformer import HyFormer,D
from experiments.kr1k.p3j_data import OUT,OLD,ROOT

ARMS=('long_bits','plain','target','bits','joint','shuffle','no_click','no_like','scaled','scaled_v2_shuffle')


class EventFormer(HyFormer):
    def __init__(self,arm):
        super().__init__('single')
        self.arm=arm
        # Use the exact P3h single-stream readout. The other two streams are masked.
        self.lengths=(200,100,20) if arm=='long_bits' else (320,1,1)
        self.tail=nn.Parameter(self.pos.weight[:120].detach().clone())
        self.feedback=nn.Linear(10,D,bias=False)
        nn.init.zeros_(self.feedback.weight)
        flags=torch.arange(8)[:,None]
        bits=((flags & torch.tensor([1,2,4]))>0).float()
        if arm=='target':
            bits[:,1:]=0
        if arm=='no_click':
            bits[:,1]=0
        if arm=='no_like':
            bits[:,2]=0
        if arm=='long_bits':
            bits[:,0]=0
        if arm=='plain':
            bits.zero_()
        extra=torch.eye(8)[:,1:] if arm=='joint' else torch.zeros(8,7)
        self.register_buffer('codes',torch.cat([bits,extra],1)*(32 if arm.startswith('scaled') else 1))

    def history_token(self,items,bins,j):
        if j:
            return super().history_token(items,bins,j)
        pos=torch.cat([self.pos.weight,self.tail])[:items.size(1)]
        z=self.encode(items)+self.time(bins)+pos+self.behavior.weight[0]
        return z+self.feedback(self.codes[items[...,2].long()])


def permute_codes(seq,seed):
    # Shuffle only between valid positions of one user-day.
    rng=np.random.default_rng(seed)
    codes=seq[:,:,2]
    valid=codes!=0
    order=np.argsort(rng.random(valid.shape)+2*(~valid),axis=1)
    assert np.all(valid[:,:-1]>=valid[:,1:])
    codes[:]=np.take_along_axis(codes,order,1)


def convert(pack,days,s,arm):
    events=[]
    aligned=[]
    for d in days:
        with np.load(OUT/f'events{d}.npz') as a,np.load(ROOT/f'day_{d}_{s}.npz') as f:
            events.append(a['merged'][f['users']])
            aligned.append(a['aligned'][f['users']])
    h,t=pack[2],pack[4]
    if arm=='long_bits':
        code=np.pad(np.concatenate(aligned),((0,0),(0,120)))
        h=torch.cat([h,torch.as_tensor(code,device=h.device)[:,:,None]],2)
    else:
        seq=np.pad(np.concatenate(events),((0,0),(0,2),(0,0)))
        items=seq[:,:,[0,1,3]]
        if arm.endswith('shuffle'):
            permute_codes(items,s+days[0])
        h=torch.as_tensor(items,device=h.device)
        t=torch.as_tensor(seq[:,:,2],device=t.device)
    return [pack[0],pack[1],h,pack[3],t,pack[5]]


def history_key(arm):
    return 'shuffle' if arm.endswith('shuffle') else 'long_bits' if arm=='long_bits' else 'union'


def run(w,s,scale_only=False):
    raw=data(w,s,False)
    plan,point=config(w,'hy',OLD,GRID)
    cache={}
    for arm in (ARMS[-2:] if scale_only else ARMS):
        key=history_key(arm)
        if key not in cache:
            cache[key]=(convert(raw[0],dates(w,14),s,arm),
                        convert(raw[1],WINDOWS[w],s,arm),*raw[2:])
        inputs=cache[key]
        fit(inputs,w,s,'hy',arm,out=OUT,plans=GRID,length=inputs[0][2].size(1),
            policy=(plan,point['fraction']),model_factory=lambda k:EventFormer(arm))


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.set_float32_matmul_precision('high')
    run(sys.argv[1],int(sys.argv[2]),'scale' in sys.argv[3:])
