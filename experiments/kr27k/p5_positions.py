"""Decompose held-out NDCG into additive rank bands without retraining."""
import json,numpy as np
from clipflow.data.slates import P,HOLD,SEEDS
from clipflow.ranking.fine.baseline import DISCOUNT,KINDS

def report():
    out={}
    ref=json.loads((P/'hold.json').read_text())['daily']
    for d in HOLD:
        for s in SEEDS:
            key=f'{d}_{s}'
            row=out[key]={}
            with np.load(P/f'{key}.npz') as a:
                size,y=a['size'],a['y']
            ideal=DISCOUNT.cumsum()[size.clip(max=10)-1]
            for k in KINDS:
                scores=np.load(P/f'scores_{k}_{key}.npy')
                z=np.take_along_axis(y,np.argsort(-scores,kind='stable')[:,:10],1)
                terms=(z*DISCOUNT/ideal[:,None]).mean(0)
                row[k]=[float(z[:,0].mean()),float(terms[0]),float(terms[1:3].sum()),float(terms[3:].sum())]
                # Tree scores stored as float32 may tie after serialization.
                np.testing.assert_allclose(terms.sum(),ref[key][k]['metrics'][2],atol=2e-5 if k=='tree' else 1e-10)
    (P/'positions.json').write_text(json.dumps(out,indent=2))
    for k in KINDS:
        a=np.array([r[k] for r in out.values()])
        print(k,a.mean(0),a.reshape(4,2,4).mean(1))

if __name__=='__main__':
    report()
