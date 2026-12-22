"""Only partitioned ordinary logs, Shanghai Apr 8 through May 4 inclusive."""
import json
import numpy as np
from clipflow.data.slates import P,ROOT,M,MS,OFFSET,read
from clipflow.data.partition import FIRST
DAYS=(19113,19114,19115,19116)
Q=P/'p9'
HOUR=3600000

def member(x,sorted_keys):
    if not len(sorted_keys):return np.zeros(x.shape,bool)
    return sorted_keys[np.searchsorted(sorted_keys,x).clip(max=len(sorted_keys)-1)]==x

def unique_targets(u,v,t,y):
    pos=y==1
    keys=u[pos]*M+v[pos]
    order=np.argsort(t[pos],kind='stable')
    truth,idx=np.unique(keys[order],return_index=True)
    return truth,t[pos][order[idx]],len(keys)

def main():
    assert FIRST==19090 and max(DAYS)==19116
    Q.mkdir(exist_ok=True)
    seen=np.zeros(M,bool)
    last=np.zeros(M,np.int32)
    first=[]
    hist=None
    for d in range(FIRST,max(DAYS)+1):
        u,v,t,y=read(d)
        if d in DAYS:
            truth,at,count=unique_targets(u,v,t,y)
            if hist is None:hist=np.unique(np.concatenate(first))
            first.clear()
            ids=truth%M
            repeat=member(truth,hist)
            prior=seen[ids]
            ever=last[ids]>0
            week=last[ids]>=d-7
            assert (prior|~ever).all() and (ever|~repeat).all()
            hour=((at-(d*MS-OFFSET))//HOUR).astype(np.int8)
            earliest=np.full(M,24,np.int8)
            np.minimum.at(earliest,v[y==1],((t[y==1]-(d*MS-OFFSET))//HOUR).astype(np.int8))
            assert (earliest[ids]<=hour).all()
            np.savez(Q/f'history{d}.npz',truth=truth,repeat=repeat,prior=prior,ever=ever,week=week,
                     hour=hour,first=earliest[ids],rows=len(y),raw=count,prior_items=int(seen.sum()),
                     week_items=int((last>=d-7).sum()))
            print(d,len(truth),prior.sum(),week.sum(),repeat.sum())
            hist=np.union1d(hist,truth)
        else:
            first.append(u[y==1]*M+v[y==1])
        seen[v]=True
        last[v[y==1]]=d

if __name__=='__main__':main()
