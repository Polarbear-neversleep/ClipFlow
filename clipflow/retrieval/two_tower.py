"""27K rolling two towers: shared negatives, exact blocked retrieval and shortlist scores."""
from collections import deque
import json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from clipflow.retrieval.tower_variants import Variant
from clipflow.data.partition import DATA,ROOT,N,FIRST,MS,OFFSET
from clipflow.retrieval.sparse import OUT,DAYS,M

SAMPLES=200000
SEEDS=(42,2026)


def features():
    info=pd.read_parquet(DATA/'video_features_basic_27k.parquet')
    ids=info.video_id.to_numpy()
    x=np.zeros((M,3),np.int32)
    x[ids,0]=info.tag+1
    x[ids,1]=np.where(info.author_id<0,0,info.author_id%8192+1)
    x[ids,2]=np.digitize(info.video_duration,[1,5000,10000,20000,30000,60000,120000])
    dt=info.upload_dt
    dates=pd.to_datetime(pd.Series(dt.unique()),format='%Y%m%d',errors='coerce')
    lut=dict(zip(dt.unique(),(dates.to_numpy().astype('datetime64[D]').astype(np.int64))))
    up=np.zeros(M,np.int32)
    up[ids]=dt.map(lut).where(lambda a:a>0,0).astype('int32')
    return x,up


def update(d,history):
    df=pd.read_parquet(ROOT/f'{d}.parquet',columns=['user_id','video_id','time_ms','long_view'])
    u,v,t,y=[df[k].to_numpy() for k in df]
    assert ((t+OFFSET)//MS==d).all()
    mask=y==1
    exp=np.bincount(v,minlength=M).astype(np.int32)
    u,v,t=u[mask],v[mask],t[mask]
    views=np.bincount(v,minlength=M).astype(np.int32)
    fast=np.bincount(v[t>=(d+1)*MS-OFFSET-MS//4],minlength=M).astype(np.int32)
    order=np.lexsort((v,t,u))
    by=np.split(v[order],np.bincount(u,minlength=N).cumsum()[:-1])
    history[:]=[np.concatenate([a,b]) for a,b in zip(history,by)]
    idx=np.random.default_rng(d).choice(len(v),SAMPLES,replace=False)
    return (exp,views,fast),(u[idx],v[idx]),(v,t)


def dynamic(counts,up,ids,d):
    exp,views,fast=[a[ids].astype(np.float32) for a in counts]
    # Same upload-age convention as P1c, frozen at midnight.
    age=d-up[ids]
    valid=(up[ids]>0)&(age>0)
    return np.column_stack([np.log1p(views),np.log1p(exp),np.log1p(fast),
            np.log1p(fast)-np.log1p((views-fast)/3),np.where(valid,np.log1p(age.clip(0,365))/6,0),valid]).astype(np.float32)


def context(history,x):
    h=np.zeros((N,136),np.float32)
    for u,v in enumerate(history):
        row=x[v[-100:]]
        h[u,:128]=np.bincount(row[:,0],minlength=128)
        h[u,128:]=np.bincount(row[:,2],minlength=8)
    return np.sqrt(h/100)


def sequence(history,x):
    tags=np.zeros((N,50),np.int32)
    for i,items in enumerate(history):
        ids=items[-50:][::-1]
        tags[i,:len(ids)]=x[ids,0]+1
    return tags


def contrast(model,q,key,neg,valid,hard):
    # Identical 8 draws and forward budget. Selection has no gradient.
    with torch.no_grad():
        scores=(q[:,None]*model.encode_item(neg.flatten(0,1),None).reshape(*neg.shape[:2],-1)).sum(-1)
        choice=scores.argmax(1) if hard else torch.zeros_like(scores[:,0],dtype=torch.long)
        chosen=neg.gather(1,choice[:,None,None].expand(-1,1,3)).squeeze(1)
        sim=scores.gather(1,choice[:,None]).squeeze(1)
    z=model.encode_item(chosen,None)
    penalty=F.softplus((q*(z-key)).sum(1)/.1)
    return (penalty*valid).mean(),torch.stack([valid.float().sum(),(sim*valid).sum(),
        (scores[:,0]*valid).sum(),((sim>scores[:,0])*valid).sum()])


def train(cache,seed,mode):
    torch.manual_seed(seed)
    attention=mode.endswith('attention')
    extra=mode.startswith(('random','hard'))
    model=Variant('attention' if attention else mode)
    stats=[]
    model.user=nn.Embedding(N,24)
    model.cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,fused=True)
    rng=torch.Generator().manual_seed(seed)
    losses=[]
    target=torch.arange(512,device='cuda')
    for _ in range(2):
        batches=[(j,idx) for j in range(3) for idx in torch.randperm(SAMPLES,generator=rng).split(512)]
        epoch=[]
        for k in torch.randperm(len(batches),generator=rng).tolist():
            j,idx=batches[k]
            h,u,v,x,dyn,*more=cache[j]
            idx=idx.cuda()
            a,b=u[idx],v[idx]
            q=model.encode_user(a,h[a],more[0][a] if attention else None)
            key=model.encode_item(x[idx],dyn[idx])
            bad=(a[:,None]==a)|(b[:,None]==b)
            bad.fill_diagonal_(False)
            loss=F.cross_entropy((q@key.T/.1).masked_fill(bad,-1e8),target[:len(a)])
            if extra:
                penalty,diag=contrast(model,q,key,more[1][idx],more[2][idx],mode.startswith('hard'))
                stats.append(diag)
                loss=loss+.5*penalty
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch.append(loss.detach())
        losses.append(float(torch.stack(epoch).mean()))
    assert np.isfinite(losses).all()
    return model.eval(),losses,(torch.stack(stats).sum(0).tolist() if stats else [])


def blocks(history,users,cat):
    lut=np.full(M,-1,np.int32)
    lut[cat]=np.arange(len(cat),dtype=np.int32)
    for i in range(0,len(users),64):
        arr=[history[u] for u in users[i:i+64]]
        idx=lut[np.concatenate(arr)]
        valid=idx>=0
        yield (torch.from_numpy(np.repeat(np.arange(len(arr)),list(map(len,arr)))[valid]),
               torch.from_numpy(idx[valid]).long())


@torch.inference_mode()
def retrieve(model,h,x,dyn,users,cat,blocked,seq=None):
    q=model.encode_user(torch.as_tensor(users,device='cuda'),h[users],seq)
    keys=torch.cat([model.encode_item(a,b) for a,b in zip(x.split(65536),dyn.split(65536))])

    tops=[]
    for batch,(a,b) in zip(q.split(64),blocked):
        score=batch@keys.T
        score[a.cuda(),b.cuda()]=-torch.inf
        tops.append(score.topk(100,dim=1).indices)
        del score
    return cat[torch.cat(tops).cpu().numpy()]


def gpu(*arrays):
    return tuple(torch.as_tensor(a,device='cuda') for a in arrays)


def run(modes,seeds,experiment=False):
    dest=OUT/'negative' if experiment else OUT
    name=lambda d,s,m:dest/f'tower{d}_{s}_{m}.npz'
    if experiment:
        assert all((dest/f'{d-j}.npz').exists() for d in DAYS for j in (1,2,3))
    torch.cuda.set_per_process_memory_fraction(.17 if experiment else .24)
    start=time.monotonic()
    x,up=features()
    history=[np.empty(0,np.int32) for _ in range(N)]
    cache=deque(maxlen=3)
    recent=deque(maxlen=7)
    for d in range(FIRST,max(DAYS)+1):
        if d>=min(DAYS)-3:
            h=context(history,x)
            seq=sequence(history,x) if experiment else None
            if d in DAYS and not all(name(d,s,mode).exists() for s in seeds for mode in modes):
                with np.load(ROOT/f'rule_{d}.npz') as f:
                    users,fast=f['users'],f['fast']
                # Include the entire 7-day hot shortlist for scoring, never for independent retrieval.
                cat=np.flatnonzero(counts[0]).astype(np.int32)
                blocked=list(blocks(history,users,cat))
                hot_block=list(blocks(history,users,fast))
                assert len(cache)==3 and [a[0] for a in cache]==[d-3,d-2,d-1]
                train_data=[gpu(*a[1:]) for a in cache]
                test=gpu(h,x[cat],dynamic(counts,up,cat,d))
                prior=np.bincount(np.concatenate([r[0] for r in recent]),
                                np.exp2((np.concatenate([r[1] for r in recent])-(d*MS-OFFSET))/10800000),minlength=M)[fast]
                tag_count=np.rint(100*h[users,:128]**2)
                prior=torch.as_tensor(np.log(prior*(1+tag_count[:,x[fast,0]]/10)),device='cuda',dtype=torch.float32)
                for s in seeds:
                    for mode in modes:
                        path=name(d,s,mode)
                        if path.exists():continue
                        if torch.cuda.mem_get_info()[0]<4*2**30:
                            raise RuntimeError('low GPU headroom, resume later')
                        model,losses,diag=train(train_data,s,mode)
                        query_seq=gpu(seq[users])[0] if model.use_seq else None
                        with torch.inference_mode():
                            top=retrieve(model,*test,users,cat,blocked,query_seq)
                            q=model.encode_user(torch.as_tensor(users,device='cuda'),test[0][users],query_seq)
                            keys=model.encode_item(*gpu(x[fast],dynamic(counts,up,fast,d)))
                            raw=q@keys.T/.1+prior/.25
                            # Mask previously long-watched items before selecting the hot pool.
                            for j,(a,b) in enumerate(hot_block):
                                raw[j*64+a.cuda(),b.cuda()]=-torch.inf
                            hot=fast[raw.topk(100,dim=1).indices.cpu().numpy()]
                        torch.save(model.state_dict(),path.with_suffix('.pt'))
                        if mode=='replay':
                            with np.load(OUT/f'tower{d}_{s}_base.npz') as old:
                                for key,arr in [('users',users),('top',top),('hot',hot)]:
                                    np.testing.assert_array_equal(old[key],arr)
                        tmp=path.with_suffix('.tmp.npz')
                        np.savez(tmp,users=users,top=top,hot=hot,loss=losses,catalog=len(cat),diag=diag)
                        tmp.replace(path)
                        print(d,s,mode,losses,len(cat),round(torch.cuda.max_memory_allocated()/2**20),round(time.monotonic()-start),flush=True)
                del train_data,test,blocked
                if modes==['replay']:return
        if d==max(DAYS):break
        prev=counts if d>FIRST else None
        counts,(u,v),past=update(d,history)
        recent.append(past)
        if d>=min(DAYS)-3:
            more=()
            if experiment:
                with np.load(dest/f'{d}.npz') as batch:
                    np.testing.assert_array_equal(u,batch['users'])
                    np.testing.assert_array_equal(v,batch['items'])
                    neg=batch['neg']
                more=(seq,x[neg.clip(min=0)],neg[:,0]>=0)
            cache.append((d,h,u,v,x[v],dynamic(prev,up,v,d),*more))


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        run(sys.argv[2:],(int(sys.argv[1]),),True)
    else:
        run(('base','time'),SEEDS)
