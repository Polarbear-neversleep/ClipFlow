"""Mechanism diagnostics only, excluded from model selection and refitting."""
import torch
from experiments.kr1k.p3c import packs, run, C, TRAIN, KINDS

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_float32_matmul_precision('high')
    for w in TRAIN:
        pack=packs(w,42,True)
        for k in KINDS:
            # Compare to grid 4 at the same LR and history to isolate depth.
            # DIN is a check for repeatability, since it ignores layer count.
            configs=[(64,4,2,100,.0005,1,1)]
            if k=='long':
                # Pair with grid 7 at LR=0.0003 without merging.
                configs.append((64,4,2,200,.0003,1,1))
            for j,cfg in enumerate(configs):
                path=C/f'probe_{w}_42_{k}_{j}.json'
                if not path.exists():
                    run(pack,k,cfg,20,42,path,True)
