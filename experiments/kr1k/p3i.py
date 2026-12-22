"""Independent history filters and query-level gates on the P3h recipe."""
import sys
import numpy as np
import torch
from torch import nn
from experiments.kr1k.p3h import data, fit, config, GRID, SEEDS, WINDOWS, dates, LENGTHS
from clipflow.ranking.fine.hyformer import HyFormer,D
from experiments.kr1k.p3i_data import OUT,ROOT,OLD

FILTERS=('base','dedup','align','both','rand_dup','rand_time','rand_both')
GATES=('half','user','candidate','both_half','both_user','both_candidate')


class Gated(HyFormer):
    def __init__(self,variant):
        super().__init__()
        self.variant=variant
        if variant!='half':
            self.net=nn.Sequential(nn.Linear(7*D,32),nn.SiLU(),nn.Linear(32,2))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def behavior_gate(self,fields,means):
        if self.variant=='half':
            return fields.new_full((*fields.shape[:2],2),.5)
        if self.variant=='user':
            fields=torch.cat([fields[:,:,:1],torch.zeros_like(fields[:,:,1:])],2)
        summaries=torch.cat(means,-1)[:,None].expand(-1,fields.size(1),-1)
        return torch.sigmoid(self.net(torch.cat([fields.flatten(2),summaries],-1)))


def compact(h,t,flags,mode,seed):
    mask=flags[...,0] if mode in ('dedup','rand_dup') else flags[...,2] if mode in ('align','rand_time') else flags[...,0]|flags[...,2]
    output=[]
    rng=np.random.default_rng(seed)
    start=0
    for n in LENGTHS:
        stop=start+n
        age=t[:,start:stop]
        valid=age>0
        keep=valid&~mask[:,start:stop]
        if mode.startswith('rand'):
            order=np.argsort(rng.random(valid.shape)+2*(~valid),axis=1)
            keep=np.argsort(order,axis=1)<keep.sum(1,keepdims=True)
        # Retain reverse chronological order, compact right padding. No backfill.
        idx=np.argsort(~keep,axis=1,kind='stable')
        a=np.concatenate([h[:,start:stop],age[...,None]],-1)*keep[...,None]
        output.append(np.take_along_axis(a,idx[...,None],1))
        start=stop
    return np.concatenate(output,1)


def modified(pack,ds,s,mode):
    flags=[]
    for day in ds:
        with np.load(ROOT/f'day_{day}_{s}.npz') as f:
            flags.append(np.load(OUT/f'flags{day}.npy')[f['users']])
    z=compact(pack[2].cpu().numpy(),pack[4].cpu().numpy(),np.concatenate(flags),mode,s+ds[0])
    z=torch.as_tensor(z,device=pack[0].device)
    return [pack[0],pack[1],z[:,:,:2],pack[3],z[:,:,2],pack[5]]


def run(w,s,modes):
    raw=data(w,s,False)
    plan,point=config(w,'hy',OLD,GRID)
    for mode in modes:
        gate=mode.split('_')[-1] if mode in GATES else None
        filter_mode='both' if mode.startswith('both_') else mode
        if filter_mode in FILTERS and filter_mode!='base':
            inputs=(modified(raw[0],dates(w,14),s,filter_mode),
                    modified(raw[1],WINDOWS[w],s,filter_mode),*raw[2:])
        else:
            inputs=raw
        label='combined' if mode=='both' else mode
        fit(inputs,w,s,'hy',label,out=OUT,plans=GRID,length=sum(LENGTHS),policy=(plan,point['fraction']),
            model_factory=lambda k:Gated(gate) if gate else HyFormer())


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.19)
    torch.set_float32_matmul_precision('high')
    for seed in SEEDS:
        run(sys.argv[1],seed,FILTERS if sys.argv[2]=='filters' else GATES)
