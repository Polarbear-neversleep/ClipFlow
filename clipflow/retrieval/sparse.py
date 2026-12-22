"""Generate independent personal lists without opening target-day feedback."""
import ctypes as ct
import time
import pandas as pd
import numpy as np
from clipflow.data.partition import ROOT,N,MS,OFFSET,FIRST
from clipflow.retrieval.popular import WINDOWS
DAYS=sorted(set().union(*WINDOWS.values()))
OUT=ROOT/'multi'
M=34000000

def retrieve(n,m,off,v,t,seenoff,seen,cap=128):
    lib=ct.CDLL(str((OUT/'sparse.so').resolve()))
    f=lib.retrieve
    f.restype=None
    f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7+[ct.c_int]
    cf=np.full((n,100),-1,np.int32)
    tr=cf.copy()
    arrays=[np.ascontiguousarray(a,dtype=np.int64 if i==2 else np.int32)
            for i,a in enumerate((off,v,t,seenoff,seen))]+[cf,tr]
    for ptr,vals in [(arrays[0],arrays[1]),(arrays[3],arrays[4])]:
        assert len(ptr)==n+1 and ptr[0]==0 and ptr[-1]==len(vals) and (np.diff(ptr)>=0).all()
        assert ((vals>=0)&(vals<m)).all()
    assert len(arrays[2])==len(v)
    f(n,m,*(a.ctypes.data for a in arrays),cap)
    return cf,tr


def positive(day):
    df=pd.read_parquet(ROOT/f'{day}.parquet',columns=['user_id','video_id','time_ms'],filters=[('long_view','=',1)])
    u,v,t=[df[k].to_numpy() for k in df]
    assert ((t+OFFSET)//MS==day).all()
    return u,v,t


def main():
    import resource
    start=time.monotonic()
    # Repeated rows count for transitions, but the ItemCF incidence matrix is binary.
    cache={}
    history=[np.empty(0,np.int32) for _ in range(N)]
    for d in range(FIRST,max(DAYS)+1):
        if d in DAYS and not (OUT/f'cpu{d}.npz').exists():
            assert sorted(cache)==list(range(d-7,d))
            u,v,t=[np.concatenate(parts) for parts in zip(*cache.values())]
            order=np.lexsort((v,t,u))
            off=np.r_[0,np.bincount(u,minlength=N).cumsum()]
            seenoff=np.r_[0,np.cumsum([len(x) for x in history])]
            cf,tr=retrieve(N,M,off,v[order],t[order],seenoff,np.concatenate(history))
            with np.load(ROOT/f'rule_{d}.npz') as f:
                users=f['users']
            np.savez(OUT/f'cpu{d}.npz',users=users,cf=cf[users],tr=tr[users])
            print(d,round(time.monotonic()-start),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                  [(a[users]>=0).sum(1).mean() for a in (cf,tr)],flush=True)
        if d==max(DAYS):break
        cache.pop(d-7,None)
        u,v,t=cache[d]=positive(d)
        by=np.split(v[np.argsort(u,kind='stable')],np.bincount(u,minlength=N).cumsum()[:-1])
        history=[np.concatenate([a,b]) for a,b in zip(history,by)]

if __name__=='__main__':
    main()
