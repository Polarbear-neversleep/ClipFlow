"""Match the LONGER recipe with both legacy and capacity-matched DIN."""
import torch
from experiments.kr1k.p3d import pack, train, Rank, TRAIN, SEEDS, RECIPES, Ranker
from torch.nn.functional import pad


class Narrow(Ranker):
    def forward(self,u,i,h,x,t):
        return super().forward(u,i,h,pad(x,(3,0)))[:,:,0]


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_float32_matmul_precision('high')
    for n in (4,7,14):
        for w in TRAIN:
            for s in SEEDS:
                data=pack(w,s,n)
                train(w,s,n,'narrow',data,lambda:Narrow('no_prior',15),RECIPES['long'])
                train(w,s,n,'wide',data,lambda:Rank('din',64,4,2),RECIPES['long'])
