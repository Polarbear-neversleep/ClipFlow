"""Paired uniform and model-mined negatives from the same day's observed non-long views."""
import numpy as np
import pandas as pd
from clipflow.retrieval.sparse import DAYS,OUT,ROOT,N,M
from clipflow.retrieval.two_tower import SAMPLES

DEST=OUT/'negative'
TRAIN=sorted({d-j for d in DAYS for j in (1,2,3)})


def draw(u,v,long,users,rng):
    # Any positive on a repeated exposure disqualifies the entire user/video pair.
    pairs=u.astype(np.int64)*M+v
    pool=np.setdiff1d(np.unique(pairs[long==0]),np.unique(pairs[long==1]),assume_unique=True)
    splits=np.searchsorted(pool,np.arange(N+1,dtype=np.int64)*M)
    lo,hi=splits[users],splits[users+1]
    result=np.full((len(users),8),-1,np.int32)
    good=hi>lo
    ix=rng.integers(lo[good,None],hi[good,None],size=(int(good.sum()),8))
    result[good]=pool[ix]%M
    return result


def build(d):
    frame=pd.read_parquet(ROOT/f'{d}.parquet',columns=['user_id','video_id','long_view'])
    u,v,y=[frame[k].to_numpy() for k in frame]
    index=np.random.default_rng(d).choice(np.flatnonzero(y==1),SAMPLES,replace=False)
    users,items=u[index],v[index]
    neg=draw(u,v,y,users,np.random.default_rng(d+100000))
    assert not (items[:,None]==neg).any()
    np.savez(DEST/f'{d}.npz',users=users,items=items,neg=neg)
    print(d,(neg[:,0]>=0).sum(),flush=True)

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    for day in TRAIN:
        build(day)
