"""Explain DIN vs LONGER rank-one swaps, never fit a gate to these observations."""
import json
import numpy as np
from clipflow.ranking.fine.hybrid import R,P,SEEDS
from clipflow.data.slates import HOLD
from experiments.kr27k.p5_eval import attribution,SOURCES

def main():
    daily={}
    for d in HOLD:
        for s in SEEDS:
            with np.load(P/f'{d}_{s}.npz') as a:
                route=attribution(a,d)
                y=a['y']
            din,long=[np.load(P/f'scores_{k}_{d}_{s}.npy') for k in ['din','long']]
            b=np.arange(len(y))
            x,z=din.argmax(1),long.argmax(1)
            drop=y[b,x]&~y[b,z]
            gain=~y[b,x]&y[b,z]
            alt=np.argsort(-long,kind='stable').argsort(1)[b,x]+1
            def count(mask,idx):
                return dict(zip(SOURCES,np.bincount(route[b,idx][mask],minlength=6).tolist()))
            daily[f'{d}_{s}']=dict(users=len(y),changed=int((x!=z).sum()),lost=int(drop.sum()),won=int(gain.sum()),
                 lost_in10=int((drop&(alt<=10)).sum()),lost_source=count(drop,x),lost_replaced_by=count(drop,z),
                 won_source=count(gain,z))
    (R/'head.json').write_text(json.dumps(daily,indent=2))
    for d in HOLD:
        rows=[daily[f'{d}_{s}'] for s in SEEDS]
        print(d,[sum(r[k] for r in rows)/2 for k in ['changed','lost','won','lost_in10']],
              [np.mean([list(r[k].values()) for r in rows],0).tolist() for k in ['lost_source','lost_replaced_by','won_source']])

if __name__=='__main__':
    main()
