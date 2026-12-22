"""P4d protocol. Split by Asia/Shanghai midnight. Keep sealed dates out."""
from collections import deque
import sys,time
import numpy as np
import pandas as pd
import torch
from clipflow.data.partition import ROOT,N,DATA,FIRST,MS,OFFSET
from clipflow.retrieval.sparse import positive,M,OUT
from clipflow.retrieval.two_tower import train,gpu,context,features,update

FIT=list(range(19098,19102))
TUNE=list(range(19102,19105))
TEST=[19105,19106,19107,19112]
NEW=FIT+TUNE+TEST
DIR=ROOT/'fusion'
assert max(FIT)<min(TUNE)<=max(TUNE)<min(TEST)

def towers(seed):
    torch.cuda.set_per_process_memory_fraction(.14)
    cache=deque(maxlen=3)
    x,_=features()
    history=[np.empty(0,np.int32) for _ in range(N)]
    start=time.monotonic()
    for d in range(FIRST,max(NEW)+1):
        path=DIR/f'{d}_{seed}.pt'
        if d in NEW and not path.exists():
            assert [a[0] for a in cache]==[d-3,d-2,d-1]
            if torch.cuda.mem_get_info()[0]<3*2**30:
                raise RuntimeError('resume after GPU memory becomes available')
            model,losses,_=train([gpu(*a[1:]) for a in cache],seed,'base')
            tmp=path.with_suffix('.tmp')
            torch.save(model.state_dict(),tmp)
            tmp.replace(path)
            print(d,seed,losses,round(time.monotonic()-start),flush=True)
        if d==max(NEW):break
        if d>=min(NEW)-3:
            h=context(history,x)
        _,(u,v),_=update(d,history)
        if d>=min(NEW)-3:
            # Base ignores the 6 time-dependent features.
            cache.append((d,h,u,v,x[v],np.zeros((len(v),6),np.float32)))

def rules():
    from clipflow.retrieval.rules import score
    df=pd.read_parquet(DATA/'video_features_basic_27k.parquet',columns=['video_id','author_id','tag'])
    authors=np.full(M,-1,np.int32)
    tags=np.zeros(M,np.int32)
    authors[df.video_id]=df.author_id
    tags[df.video_id]=df.tag+1
    recent={}
    history=[np.empty(0,np.int32) for _ in range(N)]
    for d in range(FIRST,max(NEW)+1):
        u,v,t=positive(d)
        if d in NEW and not (ROOT/f'rule_{d}.npz').exists():
            score(d,history,recent,authors,tags,np.unique(u),None,None)
            print(d,flush=True)
        recent.pop(d-7,None)
        recent[d]=(v,t)
        ix=np.lexsort((v,t,u))
        by=np.split(v[ix],np.bincount(u,minlength=N).cumsum()[:-1])
        history=[np.concatenate([a,b]) for a,b in zip(history,by)]

if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if sys.argv[1]=='rules':
        rules()
    elif sys.argv[1]=='sparse':
        import clipflow.retrieval.sparse as p4_sparse
        p4_sparse.DAYS=TEST
        p4_sparse.main()
    else:
        towers(int(sys.argv[1]))
