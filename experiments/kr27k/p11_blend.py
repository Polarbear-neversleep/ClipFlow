"""Validation sanity check for a fixed equal-weight blend."""
import sys,json
import numpy as np
from experiments.kr27k.p11_eval import params,blend
from experiments.kr27k.p11 import VA,SEEDS,ROUTES,Q,p,arrays,slab,infer,prepare,setup

if __name__=='__main__':
    setup()
    result={}
    for k in ROUTES:
        rows=[]
        for s in SEEDS:
            m,mu,sd=params(k,s,'frozen')
            for d in VA:
                a=slab(k,s,d)
                z=infer(m,prepare(arrays(a,mu,sd),'frozen'))
                def metrics(v):
                    return p.metrics(a['y'],a['size'],np.argsort(-v,kind='stable')).mean(0).tolist()
                rows.append(dict(day=d,seed=s,frozen=metrics(z),blend=metrics(blend(z,a['extra'][...,0]))))
                print(k,rows[-1])
        result[k]=rows
    (Q/'blend.json').write_text(json.dumps(result,indent=2))
