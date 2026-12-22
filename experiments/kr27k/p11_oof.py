"""Forward cross-fitting. Apr 23 bootstraps the first ranker training day."""
import json,sys,gc,time
import numpy as np
from clipflow.ranking.coarse.candidates import R,TR,VA,HOLD,SEEDS,digest
from clipflow.ranking.coarse.screen import select,take
Q=R.parent/'p11'
FIT=TR[1:]
ROUTES={'tree':50,'dcn':0}

def prior(d):
    assert d in FIT+VA+HOLD
    return [day for day in TR if day<d]

def pack(z,k):
    ok=np.isfinite(z)
    idx=select(z,ROUTES[k])
    assert take(ok,idx).all()
    rank=take(np.argsort(-z,kind='stable').argsort(),idx)+1
    safe=np.where(ok,z,0)
    mu=safe.sum(1)/ok.sum(1)
    sd=np.sqrt(np.where(ok,(z-mu[:,None])**2,0).sum(1)/ok.sum(1)).clip(.0001)
    score=(take(z,idx)-mu[:,None])/sd[:,None]
    return idx.astype('i'),np.stack([score,rank,1/rank,idx>=100],2).astype('f')

def run(k,s):
    from clipflow.ranking.coarse.dcnv2 import train,predict
    assert k in ROUTES and s in SEEDS
    lock=json.loads((R/f'{k}_lock.json').read_text())
    assert lock['step']==3
    Q.mkdir(exist_ok=True)
    for d in FIT+VA+HOLD:
        path=Q/f'{k}_{s}_{d}.npz'
        if path.exists():continue
        days=prior(d)
        folder=R if d not in FIT else Q/str(d)
        ck=folder/f'{k}_{s}_3.model'
        if d in FIT:
            folder.mkdir(exist_ok=True)
            if not ck.exists():train(k,s,days,folder)
            gc.collect()
        else:assert digest(ck)==lock['hashes'][SEEDS.index(s)]
        def save(day,z):
            assert day==d and max(days)<day
            idx,extra=pack(z,k)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,idx=idx,extra=extra,days=days,sha=digest(ck))
            tmp.replace(path)
            print('ready',path,time.ctime())
        if d in HOLD:save(d,np.load(R/f'{k}_{s}_{d}.npy'))
        else:predict(k,s,[d],[3],folder,save)

if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
