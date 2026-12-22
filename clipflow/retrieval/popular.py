"""P4b first controls. Common full-catalog vs nested-population catalogs."""
import json, time
import numpy as np
import pandas as pd
from clipflow.data.partition import DATA,ROOT,FIRST,LAST,N,MS,OFFSET

WINDOWS={'april':range(19108,19112),'may':range(19113,19117)}
SIZES=(1000,5000,N)


def rank(scores,n=100):
    # Deterministic video-id tie break, including at the cutoff.
    ids=np.flatnonzero(scores>0)
    if len(ids)<n:
        raise ValueError('insufficient catalog')
    if len(ids)>n:
        v=scores[ids]
        threshold=np.partition(v,-n)[-n]
        larger=ids[v>threshold]
        ids=np.concatenate([larger,ids[v==threshold][:n-len(larger)]])
    return ids[np.lexsort((ids,-scores[ids]))]


def measure(users,truth,ids,limit,seen):
    # Each positive contributes once, all positives count even outside the catalog.
    idx=users<limit
    u,v=users[idx],truth[idx]
    size=np.bincount(u,minlength=N)
    active=size>0
    weights=np.zeros(len(seen),np.int16)
    weights[ids]=np.arange(1,len(ids)+1)
    r=weights[v]
    hit100=np.bincount(u[r>0],minlength=N)
    valid=(r>0)&(r<=10)
    hit10=np.bincount(u[valid],minlength=N)
    dcg=np.bincount(u[valid],weights=1/np.log2(1.+r[valid].astype(float)),minlength=N)
    ideal=(1/np.log2(np.arange(2,12))).cumsum()[np.minimum(size,10)-1]
    warm=np.bincount(u[seen[v]],minlength=N)
    def avg(x):
        return float((x[active]/size[active]).mean())
    return dict(active=int(active.sum()),warm=avg(warm),recall100=avg(hit100),recall10=avg(hit10),
                ndcg10=float((dcg[active]/ideal[active]).mean()),hit_lists=int((hit100>0).sum()))


def run():
    import resource
    assert (ROOT/'partition.json').is_file()
    order=np.load(ROOT/'cohort.npy')
    cohort=np.argsort(order)
    n=34000000
    seen={k:np.zeros(n,bool) for k in SIZES}
    hist={}
    daily={}
    started=time.monotonic()
    for day in range(FIRST,LAST+1):
        df=pd.read_parquet(ROOT/f'{day}.parquet',columns=['user_id','video_id','time_ms','long_view'])
        u=cohort[df.user_id.to_numpy()].astype(np.int32)
        v=df.video_id.to_numpy()
        t=df.time_ms.to_numpy()
        assert ((t+OFFSET)//MS==day).all()
        pos=df.long_view.to_numpy()==1
        if any(day in days for days in WINDOWS.values()):
            assert len(hist)==7
            # User-major unique keys; no use of evaluation labels for ranking.
            code=np.unique(u[pos].astype(np.int64)*n+v[pos])
            users,truth=code//n,code%n
            daily[day]={}
            for limit in SIZES:
                decay=np.zeros(n,np.float64)
                for past,(pu,pv,pt) in hist.items():
                    assert past<day and pt.max()<day*MS-OFFSET
                    keep=pu<limit
                    if past==day-1:
                        pop=rank(np.bincount(pv[keep]))
                    np.add.at(decay,pv[keep],np.exp2((pt[keep]-(day*MS-OFFSET))/10800000))
                fast=rank(decay)
                del decay
                for eval_size in sorted({1000,limit}):
                    for name,ids in [('pop24',pop),('decay3',fast)]:
                        key=f'{limit}_{eval_size}_{name}'
                        daily[day][key]=measure(users,truth,ids,eval_size,seen[limit])
            print(day,daily[day][f'{N}_{N}_decay3'],flush=True)
        for k in SIZES:
            seen[k][v[u<k]]=True
        hist.pop(day-7,None)
        hist[day]=(u[pos],v[pos],t[pos])
        del df
    summary={w:{k:{m:float(np.mean([daily[d][k][m] for d in ds])) for m in row}
                for k,row in daily[ds[0]].items()} for w,ds in WINDOWS.items()}
    result=dict(summary=summary,daily=daily,seconds=time.monotonic()-started,
                peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    (ROOT/'popular.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
