"""Replay pre-cutoff routes. Keep original 100 first; pad only after dedup."""
import json,sys
import numpy as np
import torch
from clipflow.data.slates import Builder,P,OUT,checkpoint,load_lock,LOCK,M,encode,score,fresh_list,HOLD
from clipflow.retrieval.gate import replay,GRID,choose
from clipflow.ranking.fine.baseline import load
from clipflow.ranking.fine.selection import TR,VA,SEEDS
from clipflow.evaluation.audit import digest

R=P/'p10'
D=TR+VA+HOLD
K=312
assert D==list(range(19105,19117))

def union(arrays):
    ids=np.concatenate(arrays,1)
    order=ids.argsort(1,kind='stable')
    v=np.take_along_axis(ids,order,1)
    ok=v>=0
    ok[:,1:] &= v[:,1:]!=v[:,:-1]
    keep=np.empty_like(ok)
    np.put_along_axis(keep,order,ok,1)
    assert keep.sum(1).max()<=K
    return np.take_along_axis(np.where(keep,ids,-1),(~keep).argsort(1,kind='stable')[:,:K],1)

def ranks(pool,sources):
    # Row-specific search; 101 means absent.
    n=len(pool)
    offset=np.arange(n,dtype=np.int64)[:,None]*M
    key=(pool+offset).ravel()
    index=key.argsort()
    table=key[index]
    out=np.full((*pool.shape,len(sources)),101,np.uint8)
    for j,src in enumerate(sources):
        a,b=np.where(src>=0)
        q=offset[a,0]+src[a,b]
        pos=table.searchsorted(q).clip(max=len(table)-1)
        ok=table[pos]==q
        out.reshape(-1,len(sources))[index[pos[ok]],j]=b[ok]+1
    return out

def build(s,b,cfg,*,forward=None):
    d,seed=s.day,s.seed
    stem=f'{d}_{seed}'
    path=R/f'{stem}.npz'
    if path.exists():return
    if forward is None:
        assert digest(checkpoint(d,seed))==json.loads((P/'audit.json').read_text())['days'][stem]['checkpoint']
        a=load(d,seed)
    else:
        assert 19118<=d<=19120
        a=forward(d,seed)
    np.testing.assert_array_equal(a['h'],b.h)
    np.testing.assert_array_equal(a['u'],s.users)
    np.testing.assert_array_equal(a['size'],np.diff(s.off))
    with np.load(OUT/f'cpu{d}.npz') as f:
        np.testing.assert_array_equal(s.users,f['users'])
        cf,tr=f['cf'],f['tr']
    w=torch.as_tensor(np.array(GRID)[choose(s.x,cfg['gates'][cfg['winner']])],device=s.tower.device,dtype=torch.float32)[:,None]
    hot=s.fast[(s.tower+s.prior/(w*s.ratio)).masked_fill_(s.mask,-torch.inf).topk(100,1).indices.cpu().numpy()]
    _,anchor=score([s.rule,hot],s.off,s.truth,3,emit=True)
    c2,t2=fresh_list(cf,s.heat),fresh_list(tr,s.heat)
    _,mixed=score([anchor,c2,t2],s.off,s.truth,1,5,True)
    mismatch=(mixed!=a['pool']).any(1)
    print(stem,'different lists',mismatch.sum())
    assert mismatch.mean()<.01
    n=len(mixed)
    pool=union([a['pool'],hot,s.rule[:,90:],cf,tr]).astype(np.int32)
    np.testing.assert_array_equal(pool[:,:100],a['pool'])
    valid=pool>=0
    ids=pool.clip(min=0)
    y=np.isin(s.users.astype(np.int64)[:,None]*M+ids,b.gt,kind='sort')&valid
    np.testing.assert_array_equal(y[:,:100],a['y'])
    item=encode(b.x,ids)
    np.testing.assert_array_equal(item[:,:100],a['i'])
    lookup=np.full(M,-1,np.int32)
    lookup[s.fast]=np.arange(len(s.fast))
    x=np.empty((n,K,23),np.float32)
    r=np.empty((n,K,7),np.uint8)
    for j in range(0,n,512):
        sl=slice(j,j+512)
        v,h,it=ids[sl],b.h[sl],item[sl]
        r[sl]=ranks(pool[sl],[z[sl] for z in (hot,s.rule,cf,tr,c2,t2,anchor)])
        rh,rule,c,t,_,_,main=r[sl].transpose(2,0,1)
        ix=lookup[v]
        def get(z):
            return np.where(ix>=0,z[sl].cpu().numpy()[np.arange(len(v))[:,None],ix],0)
        exp,pos,short=[col[v].astype(float) for col in b.counts]
        rank=np.where(np.arange(K)<100,np.arange(K)+1,90)
        def match(k,l):
            return (it[:,:,k,None]==h[:,None,:l,k]).sum(2)
        fields=[rank,1/rank,np.log1p(s.heat[v]),np.log1p(exp),np.log1p(pos),np.log1p(short),
                (pos+1)/(exp+5),(short+1)/(pos+4),ix>=0,get(s.prior),get(s.tower),
                rule<=100,c<=100,t<=100,main>100,(main>90)&(main<=100),
                s.x[sl,0,None],s.x[sl,1,None],match(0,200),match(0,10),match(1,200),
                it[:,:,0]==h[:,0:1,0],it[:,:,1]==h[:,0:1,1]]
        x[sl]=np.stack(np.broadcast_arrays(*fields),-1)
    err=np.abs(x[:,:100]-a['x']).max((1,2))
    assert err[~mismatch].max()<.0001 and np.isfinite(x).all(),err.max()
    x[:,:100]=a['x']
    row=dict(lists=n,union=int(valid.sum()),hits=int(y.sum()),baseline=int(y[:,:100].sum()),
             different=int(mismatch.sum()),max_abs=float(err[~mismatch].max()))
    print(stem,row)
    np.savez(R/'pending.npz',pool=pool,i=item,y=y,x=x,r=r,size=a['size'])
    (R/(stem+'.json')).write_text(json.dumps(row))
    (R/'pending.npz').replace(path)

if __name__=='__main__':
    R.mkdir(exist_ok=True)
    b=Builder()
    days=[d for d in D if any(not (R/f'{d}_{s}.npz').exists() for s in SEEDS)]
    with torch.inference_mode():
        if days:
            for s in replay(days,checkpoint,b.prepare,device='cpu'):
                build(s,b,load_lock(LOCK))
