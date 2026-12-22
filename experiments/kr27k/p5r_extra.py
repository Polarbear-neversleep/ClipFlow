"""Build auxiliary labels only for TRAIN; histories use persistent ordinary event IDs."""
import json
import numpy as np
import pandas as pd
from clipflow.data.slates import ROOT,P,TRAIN,VAL,HOLD,SEEDS,MS,OFFSET,M,encode,contains
from clipflow.data.partition import FIRST,N
from clipflow.retrieval.two_tower import features
R=P/'revive'
LENS=[50,25,10]

def push(old,events,ids,k):
    # events sorted by user,time,video,original row. Use reverse rank per user.
    u=events[0][ids]
    ends=np.bincount(u,minlength=N).cumsum()
    pos=ends[u]-1-np.arange(len(u))
    keep=pos<k
    out=np.zeros_like(old)
    dst=(u[keep],pos[keep])
    for j,a in enumerate(events[1:]):
        out[dst+(j,)]=a[ids[keep]]
    count=np.diff(np.r_[0,ends])
    prev=np.arange(k)[None,:]-count[:,None]
    a,b=np.nonzero(prev>=0)
    out[a,b]=old[a,prev[a,b]]
    return out

def merge(seq):
    # Rows may repeat across branches, with ID unique to a single exposure.
    ids=seq[:,:,2]
    order=np.lexsort((-ids,-seq[:,:,0],-seq[:,:,1]),axis=1)
    rows=np.take_along_axis(seq,order[:,:,None],1)
    flags=np.take_along_axis(np.broadcast_to(np.repeat([1,2,4],LENS),ids.shape),order,1)
    start=np.column_stack([np.ones(len(rows),bool),np.diff(rows[:,:,2],axis=1)!=0])
    dst=start.cumsum(1)-1
    bits=np.zeros_like(ids)
    np.bitwise_or.at(bits,(np.arange(len(ids))[:,None],dst),flags*(rows[:,:,2]>0))
    top=np.argsort(~start,kind='stable')[:,:50]
    chosen=np.take_along_axis(rows,top[:,:,None],1)
    chosen[bits[:,:50]==0]=0
    return chosen,bits[:,:50]

def build():
    R.mkdir(exist_ok=True)
    x,_=features()
    buffers=[np.zeros((N,k,3),np.int64) for k in LENS]
    audit={}
    for d in range(FIRST,max(HOLD)+1):
        if d>=min(TRAIN):
            with np.load(P/f'{d}_42.npz') as a:
                users=a['u']
                seq=np.concatenate(buffers,axis=1)[users]
                merged,bits=merge(seq)
                def pack(rows):
                    valid=rows[:,:,2]>0
                    age=(1+(d*MS-OFFSET-rows[:,:,1])//1000)*valid
                    assert (rows[:,:,1]<d*MS-OFFSET).all()
                    return encode(x,rows[:,:,0])*valid[:,:,None],age.astype(np.int32)
                h,t=pack(seq)
                e,dt=pack(merged)
                np.testing.assert_array_equal(h[:,:50],a['h'][:,:50])
                np.testing.assert_array_equal(t[:,:50],a['age'][:,:50])
                np.savez(R/f'extra{d}.npz',u=users,multi=h,mt=t,events=np.dstack([e,bits.astype(np.int16)]),et=dt)
                audit[str(d)]=dict(bits=np.bincount(bits.ravel(),minlength=8).tolist())
                print(d,audit[str(d)])
        if d==max(HOLD):break
        df=pd.read_parquet(ROOT/f'{d}.parquet',columns=['user_id','video_id','time_ms','long_view','is_click','is_like','is_rand'])
        u,v,t,y,c,l,r=[df[k].to_numpy() for k in df]
        assert not r.any() and ((t+OFFSET)//MS==d).all()
        if d in TRAIN:
            key=u.astype(np.int64)*M+v
            for s in SEEDS:
                with np.load(P/f'{d}_{s}.npz') as a:
                    target=a['u'].astype(np.int64)[:,None]*M+a['pool']
                    labels=np.stack([contains(target,key[f==1]) for f in [c,l]],2)
                    audit[str(d)][str(s)]=labels.sum((0,1)).tolist()
                    np.save(R/f'label{d}_{s}.npy',labels)
        order=np.lexsort((v,t,u))
        ev=(u,v,t,np.arange(len(u),dtype=np.int64)+d*1000000000)
        buffers=[push(old,ev,order[f[order]==1],k) for old,k,f in zip(buffers,LENS,[y,c,l])]
    (R/'behavior_audit.json').write_text(json.dumps(audit,indent=2))

def attach(raw,days,s,train):
    parts=[]
    for d in days:
        with np.load(P/f'{d}_{s}.npz') as a,np.load(R/f'extra{d}.npz') as e:
            np.testing.assert_array_equal(e['u'],a['u'])
            mask=a['y'].any(1) if train else slice(None)
            z={k:e[k][mask] for k in e.files}
            if train:z['aux']=np.load(R/f'label{d}_{s}.npy')[mask]
            parts.append(z)
    for key in parts[0]:
        val=np.concatenate([z[key] for z in parts])
        if key=='u':np.testing.assert_array_equal(val,raw['u'])
        else:raw[key]=val

def convert(raw,a):
    if a=='multi':return dict(raw,h=raw['multi'],age=raw['mt'])
    if a in ('plain','bits'):return dict(raw,h=raw['events'],age=raw['et'])
    return dict(raw,y=np.dstack([raw['y'],raw['aux']])) if 'aux' in raw else raw

if __name__=='__main__':
    build()
