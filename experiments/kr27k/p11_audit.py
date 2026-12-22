"""April-only training/evaluation drift diagnostics. CPU only, prior to May comparison."""
import json,time
import numpy as np
from experiments.kr27k.p11 import Q,ROUTES,SEEDS,FIT,VA,slab,take,p,arrays
from experiments.kr27k.p11_eval import params
from clipflow.inference.cache import Fast
import torch
from experiments.kr27k.p11 import P7,tag,digest,HASH,model
from clipflow.data.partition import N

def cpu(s,arm):
    path=P7/f'lite200_{s}_1.pt' if arm=='frozen' else Q/f'common_{s}_old.pt'
    expected=HASH[SEEDS.index(s)] if arm=='frozen' else json.loads(path.with_suffix('.json').read_text())['sha']
    assert digest(path)==expected
    state,mu,sd=torch.load(path,map_location='cpu',weights_only=True)
    m=model(arm,s)
    m.load_state_dict(state)
    return Fast(m),mu.numpy(),sd.numpy()

def check(a,m):
    fast,mu,sd=m
    x=a['x']
    if len(mu)>23:x=np.pad(x,((0,0),(0,0),(0,len(mu)-23)))
    data=arrays({**a,'x':x},mu,sd)
    z=torch.cat([fast(*(v[j:j+128] for v in data[:-1])) for j in range(0,len(x),128)]).numpy()
    return p.metrics(a['y'],a['size'],np.argsort(-z,kind='stable')).mean(0).tolist()

def stats(a):
    score,rank,rr,new=a['extra'].transpose(2,0,1)
    y=a['y']
    top=rank<=10
    assert (top.sum(1)==10).all()
    idx=np.argsort(rank,kind='stable')
    groups=[top,rank==1,rank<=50,new==1,rank>100]
    return dict(n=len(y),score_quantiles=np.quantile(score,[.05,.5,.95,.99]).tolist(),
                rate=[float(y[m].mean()) if m.any() else None for m in groups],
                count=[int(m.sum()) for m in groups],hits=int(y.sum()),new_hits=int(y[new==1].sum()),
                coarse=p.metrics(y,a['size'],idx).mean(0).tolist())

if __name__=='__main__':
    import sys
    s=int(sys.argv[1])
    refs={k:cpu(s,k) for k in ('frozen','old')}
    result={}
    for d in FIT+VA:
        for k in ROUTES:
            a=slab(k,s,d)
            row=stats(a)
            print(k,s,d,row['coarse'],row['rate'],time.ctime())
            if d in VA:
                for arm,m in refs.items():row[arm]=check(a,m)
            result[f'{k}_{d}']=row
    (Q/f'audit_{s}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
