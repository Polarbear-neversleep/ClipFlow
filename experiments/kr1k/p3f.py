"""Matched 200-event tuning and source ablations."""
import sys
import torch
from experiments.kr1k.p3e import ROOT, PLANS, packs, fit, SEEDS

OUT=ROOT/'f'
GRID=PLANS+('slow','fast')


def run(k,w):
    data=packs(w,42,True)
    for plan in GRID:
        fit(data,w,42,k,plan,out=OUT,plans=GRID,length=200)
    for s in SEEDS:
        fit(packs(w,s,False),w,s,k,'selected',out=OUT,plans=GRID,length=200)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.23)
    torch.set_float32_matmul_precision('high')
    for window in sys.argv[2:]:
        run(sys.argv[1],window)
