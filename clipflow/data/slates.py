"""Frozen P4d -> daily 100-way slates. Target feedback only for labels and audits."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from clipflow.retrieval.gate import replay,DIR,TEST,OUT,ROOT,MS,OFFSET,M,score,fresh_list,SEEDS,TUNE
from experiments.kr27k.p4d_eval import load_lock,apply

P=Path('runs/p5')
TRAIN=list(range(19105,19112))
VAL=[19112]
HOLD=list(range(19113,19117))
LOCK='e5e16d8d4426eae21b2b963f4c867bc73c0c46b04b321a56e1fef304865929bf'
FIELDS='rank rr heat impressions views views6 rate acceleration hot prior tower rule cf transition supplement tail log_history log_week tag_count recent_tag duration_count last_tag last_duration'.split()
ROUTES='shared tower tail cf tr both'.split()

def contains(keys,table):
    a=np.sort(table.ravel())
    return a[np.searchsorted(a,keys).clip(max=len(a)-1)]==keys

def checkpoint(d,s):
    return DIR/f'{d}_{s}.pt' if d in TEST else OUT/f'tower{d}_{s}_base.pt'

def read(d):
    a=pd.read_parquet(ROOT/f'{d}.parquet',columns=['user_id','video_id','time_ms','long_view','is_rand'])
    u,v,t,y,r=[a[k].to_numpy() for k in a]
    assert ((t+OFFSET)//MS==d).all() and (r==0).all() and ((y==0)|(y==1)).all()
    return u.astype(np.int64),v,t,y

def encode(x,v):
    a=x[v][...,[0,2]]+1
    assert a[...,0].max()<128 and a[...,1].max()<10 and a.min()>0
    return a.astype(np.int16)

class Builder:
    def prepare(self,d,users,history,x,times):
        self.x=x
        self.h=np.zeros((len(users),200,2),np.int16)
        self.age=np.zeros(self.h.shape[:2],np.int32)
        ids=np.zeros_like(self.age)
        cutoff=d*MS-OFFSET
        for j,i in enumerate(users):
            v=history[i][-200:][::-1]
            dt=cutoff-times[i][-200:][::-1]
            assert len(v)==len(dt) and (dt>0).all() and (np.diff(dt)>=0).all()
            ids[j,:len(v)]=v
            self.age[j,:len(v)]=1+dt//1000
        self.h=encode(x,ids)*(self.age>0)[...,None]
        _,v,t,y=read(d-1)
        self.counts=[np.bincount(a,minlength=M).astype(np.int32) for a in (v,v[y==1],v[(y==1)&(t>=cutoff-MS//4)])]
        u,v,t,y=read(d)
        self.exposed=u*M+v
        self.gt=np.unique(self.exposed[y==1])
        print('prepared',d,len(users))

    def build(self,s,cfg,*,forward=False,tower_path=checkpoint):
        d,seed,u=s.day,s.seed,s.users.astype(np.int64)
        with np.load(OUT/f'cpu{d}.npz') as a:
            np.testing.assert_array_equal(u,a['users'])
            cf,tr=a['cf'],a['tr']
        anchor=apply(s,cfg['winner'],cfg)[0]
        ref,pool=score([anchor,fresh_list(cf,s.heat),fresh_list(tr,s.heat)],s.off,s.truth,1,5,True)
        if forward:
            assert 19118<=d<=19120 and not (P/f'{d}_{seed}.npz').exists()
        elif d in TEST:
            with np.load(DIR/f'pool_{d}_{seed}.npz') as a:
                np.testing.assert_array_equal(pool,a['winner'])
        else:
            with np.load(OUT/f'tower{d}_{seed}_base.npz') as a:
                np.testing.assert_array_equal(s.pool('raw',.25)[1][:,:90],a['hot'][:,:90])
        assert (np.diff(np.sort(pool,axis=1),axis=1)>0).all() and pool.min()>=0
        base=u[:,None]*M
        key=base+pool
        def member(a):
            return contains(key,np.where(a>=0,base+a,-1))
        main,rule,c,t,tail=map(member,[anchor,s.rule,cf,tr,anchor[:,90:]])
        assert (main|c|t).all()
        route=np.where(main,np.where(tail,2,(~rule).astype(int)),2+c.astype(int)+2*t).astype(np.int8)
        size=np.diff(s.off)
        np.testing.assert_array_equal(self.gt,np.repeat(u,size)*M+s.truth)
        y=contains(key,self.gt)
        exposed=contains(key,self.exposed)
        assert not (y&~exposed).any()
        np.testing.assert_array_equal(ref[:,3],y.sum(1))
        item=encode(self.x,pool)
        lookup=np.full(M,-1,np.int32)
        lookup[s.fast]=np.arange(len(s.fast))
        ix=lookup[pool]
        def get(z):
            return np.where(ix>=0,z.cpu().numpy()[np.arange(len(u))[:,None],ix],0)
        exp,v,v6=[a[pool].astype(float) for a in self.counts]
        rank=np.broadcast_to(np.arange(1,101),pool.shape)
        def match(field,n):
            out=np.empty_like(pool)
            for j in range(0,len(u),512):
                sl=slice(j,j+512)
                out[sl]=(item[sl,:,field,None]==self.h[sl,None,:n,field]).sum(2)
            return out
        fields=[rank,1/rank,np.log1p(s.heat[pool]),np.log1p(exp),np.log1p(v),np.log1p(v6),
                (v+1)/(exp+5),(v6+1)/(v+4),ix>=0,get(s.prior),get(s.tower),rule,c,t,~main,tail,
                s.x[:,0,None],s.x[:,1,None],match(0,200),match(0,10),match(1,200),
                item[:,:,0]==self.h[:,0:1,0],item[:,:,1]==self.h[:,0:1,1]]
        x=np.stack(np.broadcast_arrays(*fields),-1,dtype=np.float32)
        assert x.shape[-1]==len(FIELDS) and np.isfinite(x).all()
        path=P/f'{d}_{seed}.npz'
        np.savez(path,u=u.astype(np.int32),i=item,h=self.h,x=x,age=self.age,y=y,size=size,route=route,pool=pool)
        row=dict(users=len(u),truth=len(self.gt),exposed=int(exposed.sum()),hits=int(y.sum()),
                 zero=int((y.sum(1)==0).sum()),multi=int((y.sum(1)>1).sum()),
                 history200=int((self.age[:,-1]>0).sum()),reference=ref[:,:3].mean(0).tolist(),
                 checkpoint=hashlib.sha256(tower_path(d,seed).read_bytes()).hexdigest(),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(path,row)
        return row

if __name__=='__main__':
    assert max(TUNE)<min(TRAIN)<max(TRAIN)<min(VAL)<=max(VAL)<min(HOLD) and max(HOLD)==19116
    P.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.22)
    cfg=load_lock(LOCK)
    b=Builder()
    audit=dict(lock=LOCK,winner=cfg['winner'],fields=FIELDS,train=TRAIN,val=VAL,hold=HOLD,days={})
    with torch.inference_mode():
        for s in replay(TRAIN+VAL+HOLD,checkpoint,b.prepare):
            audit['days'][f'{s.day}_{s.seed}']=b.build(s,cfg)
            (P/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
