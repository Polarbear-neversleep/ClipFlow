"""Bounded-memory port of the 1K rule shortlist to daily 27K shards."""
from collections import Counter
import json,time
import numpy as np
import pandas as pd
from clipflow.data.partition import DATA,ROOT,FIRST,LAST,N,MS,OFFSET
from clipflow.retrieval.popular import WINDOWS,rank

def evaluate(pools,users,truth,size):
    key=users[:,None].astype(np.int64)*34000000+pools
    hits=truth[np.searchsorted(truth,key).clip(max=len(truth)-1)]==key
    r=hits.sum(1)
    disc=1/np.log2(np.arange(2,12))
    return dict(recall100=float((r/size).mean()),recall10=float((hits[:,:10].sum(1)/size).mean()),
                ndcg10=float(((hits[:,:10]@disc)/disc.cumsum()[np.minimum(size,10)-1]).mean()),
                hits=int(r.sum()),lists=int((r>0).sum()))


def score(day,history,recent,authors,tags,users,truth,size):
    t=day*MS-OFFSET
    v=np.concatenate([r[0] for r in recent.values()])
    dt=np.concatenate([r[1] for r in recent.values()])-t
    assert dt.max()<0 and dt.min()>=-7*MS
    fast_heat=np.bincount(v,np.exp2(dt/10800000))
    fast=rank(fast_heat,2000)
    prior=fast_heat[fast]
    del fast_heat
    slow=np.bincount(v,np.exp2(dt/21600000))
    ids=np.flatnonzero(slow>0).astype(np.int32)
    ids=ids[authors[ids]>=0]
    ids=ids[np.lexsort((ids,-slow[ids],authors[ids]))]
    author_idx=authors[ids]
    del slow,v,dt
    hot_lookup={j:i for i,j in enumerate(fast.tolist())}
    counts=np.zeros((len(users),128),np.int32)
    blocked=np.zeros((len(users),2000),bool)
    extras=np.full((len(users),100),-1,np.int32)
    for i,u in enumerate(users):
        h=history[u]
        watched=set(h.tolist())
        ix=[hot_lookup[j] for j in watched if j in hot_lookup]
        blocked[i,ix]=True
        tail=h[-100:]
        counts[i]=np.bincount(tags[tail],minlength=128)
        pref=Counter(authors[tail].tolist()).most_common(20)
        a=np.asarray([j for j,_ in pref],dtype=author_idx.dtype)
        starts=author_idx.searchsorted(a)
        stops=author_idx.searchsorted(a,side='right')
        extra=[]
        for lo,hi in zip(starts,stops):
            if hi>lo:
                extra.extend(j for j in ids[lo:hi].tolist() if j not in watched)
                if len(extra)>=100:
                    break
        extras[i,:min(100,len(extra))]=extra[:100]
    assert (~blocked).sum(1).min()>=100
    out={}
    for name in (('tag',) if truth is None else ('decay','unseen','tag')):
        pools=[]
        for j in range(0,len(users),512):
            mask=blocked[j:j+512]
            w=np.broadcast_to(prior,mask.shape).copy()
            if name=='tag':
                w*=1+counts[j:j+512][:,tags[fast]]/10
            if name!='decay':
                w[mask]=0
            pools.append(fast[np.argsort(-w,axis=1,kind='stable')[:,:100]])
        pool=np.concatenate(pools)
        if truth is not None:out[name]=evaluate(pool,users,truth,size)
    merged=pool.copy()
    for i,row in enumerate(pool):
        lead=row[:90].tolist()
        extra=extras[i][extras[i]>=0].tolist()
        merged[i]=list(dict.fromkeys(lead+extra+row[90:].tolist()))[:100]
    assert (np.diff(np.sort(merged,axis=1),axis=1)>0).all()
    if truth is not None:out['author']=evaluate(merged,users,truth,size)
    np.savez_compressed(ROOT/f'rule_{day}.npz',users=users,pool=merged,tag=pool,fast=fast)
    return out


def run():
    import resource
    start=time.monotonic()
    assert (ROOT/'partition.json').exists()
    df=pd.read_parquet(DATA/'video_features_basic_27k.parquet',columns=['video_id','author_id','tag'])
    authors=np.full(34000000,-1,np.int32)
    tags=np.zeros(34000000,np.int32)
    authors[df.video_id]=df.author_id
    tags[df.video_id]=df.tag+1
    assert tags.min()>=0 and tags.max()<128
    del df
    recent={}
    history=[np.empty(0,np.int32) for _ in range(N)]
    daily={}
    ref=json.loads((ROOT/'popular.json').read_text())
    for day in range(FIRST,LAST+1):
        frame=pd.read_parquet(ROOT/f'{day}.parquet',columns=['video_id','user_id','time_ms','long_view'])
        frame=frame.loc[frame.long_view==1]
        u,v,t=[frame[k].to_numpy() for k in ('user_id','video_id','time_ms')]
        ix=np.lexsort((v,t))
        if any(day in days for days in WINDOWS.values()):
            truth=np.unique(u.astype(np.int64)*34000000+v)
            users,size=np.unique(truth//34000000,return_counts=True)
            daily[day]=score(day,history,recent,authors,tags,users,truth,size)
            for key in ('recall100','recall10','ndcg10'):
                np.testing.assert_allclose(daily[day]['decay'][key],ref['daily'][str(day)]['27285_27285_decay3'][key])
            print(day,daily[day]['author'],flush=True)
        recent.pop(day-7,None)
        recent[day]=(v.copy(),t.copy())
        order=ix[np.argsort(u[ix],kind='stable')]
        by_user=np.split(v[order],np.bincount(u,minlength=N).cumsum()[:-1])
        history=[np.concatenate([h,y]) for h,y in zip(history,by_user)]
    summary={w:{k:{m:float(np.mean([daily[d][k][m] for d in ds])) for m in row}
                for k,row in daily[ds[0]].items()} for w,ds in WINDOWS.items()}
    result=dict(summary=summary,daily=daily,seconds=time.monotonic()-start,
                peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    (ROOT/'rules.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    run()
