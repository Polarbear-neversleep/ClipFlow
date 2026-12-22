"""Choose score calibration and user-conditioned mixing using strictly earlier days."""
import json,sys,hashlib
from collections import deque
import numpy as np
import torch
from experiments.kr27k.p4d_data import FIT,TUNE,TEST,DIR,ROOT,N,FIRST,M,MS,OFFSET
from clipflow.retrieval.sparse import positive,OUT
from clipflow.retrieval.compare import score,fresh_list,credit
from clipflow.retrieval.two_tower import Variant,features,context,blocks,SEEDS

GRID=[.125,.25,.375,.5,.625,.75,1.,1.25,1.5,2.]
SCALE=np.array([.02,.005,.04])
REG=[.01,.1,1.,10.]
FEATURES=['log_history','log_week','tag_peak','entropy','seen_fraction','prior_sd','tower_sd','correlation','prior_gap','tower_gap']
LOCK=DIR/'locked.json'


def utility(values):
    return (values[...,:3]/SCALE).mean(-1)


def summarize(z):
    return [*z[:,:3].mean(0).tolist(),*z[:,3:9].sum(0).tolist()]


def standard(a,valid):
    denom=valid.sum(1,keepdim=True).clamp_min(1)
    centered=(a-(a*valid).sum(1,keepdim=True)/denom)*valid
    sd=((centered.square().sum(1,keepdim=True)/denom).clamp_min(1e-8)).sqrt()
    return centered/sd,sd


def fit_gate(x,y,reg):
    # Counterfactual rewards for all actions are observed on historical slates.
    mu=x.mean(0)
    sd=x.std(0).clip(.001)
    a=((x-mu)/sd).clip(-4,4)
    diff=y-y[:,1:2]
    mean=diff.mean(0)
    coef=np.linalg.solve(a.T@a+len(a)*reg*np.eye(a.shape[1]),a.T@(diff-mean))
    return [v.tolist() for v in (mu,sd,mean,coef)]


def choose(x,gate):
    mu,sd,mean,coef=map(np.asarray,gate)
    return np.argmax(((x-mu)/sd).clip(-4,4)@coef+mean,axis=1)


def replay(days,checkpoint=None,prepare=None,device='cuda'):
    x,_=features()
    history=[np.empty(0,np.int32) for _ in range(N)]
    times=[np.empty(0,np.int64) for _ in range(N)] if prepare else None
    recent=deque(maxlen=7)
    for d in range(FIRST,max(days)+1):
        u,v,t=positive(d)
        if d in days:
            with np.load(ROOT/f'rule_{d}.npz') as r:
                users,fast,rule=r['users'],r['fast'],r['pool']
            assert len(recent)==7 and max(z[1].max() for z in recent)<d*MS-OFFSET
            heat=np.zeros(M)
            for vv,tt,_ in recent:
                np.add.at(heat,vv,np.exp2((tt-(d*MS-OFFSET))/10800000))
            h=context(history,x)[users]
            freq=np.rint(100*h[:,:128]**2)
            prob=freq/freq.sum(1,keepdims=True).clip(1)
            p=np.log(heat[fast]*(1+freq[:,x[fast,0]]/10))
            mask=np.ones(p.shape,bool)
            for j,(a,b) in enumerate(blocks(history,users,fast)):
                mask[j*64+a.numpy(),b.numpy()]=False
            assert mask.sum(1).min()>=100
            sizes=np.array([len(history[i]) for i in users])
            weekly=sum((np.bincount(ids,minlength=N) for _,_,ids in recent))[users]
            base_features=[np.log1p(sizes),np.log1p(weekly),prob.max(1),
                 -(prob*np.log(prob.clip(1e-8))).sum(1),1-mask.mean(1)]
            code=np.unique(u.astype(np.int64)*M+v)
            target,size=np.unique(code//M,return_counts=True)
            np.testing.assert_array_equal(users,target)
            off,truth=np.r_[0,size.cumsum()],code%M
            if prepare is not None:
                prepare(d,users,history,x,times)
            for seed in SEEDS:
                model=Variant('base')
                model.user=torch.nn.Embedding(N,24)
                path=checkpoint(d,seed) if checkpoint else DIR/f'{d}_{seed}.pt'
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                model.to(device).eval()
                logits=model.encode_user(torch.as_tensor(users,device=device),torch.as_tensor(h,device=device),None)@model.encode_item(torch.as_tensor(x[fast],device=device),None).T/.1
                yield Slate(d,seed,users,fast,rule,off,truth,heat,base_features,p,mask,logits)
        if d==max(days):break
        recent.append((v,t,u))
        order=np.lexsort((v,t,u))
        chunks=np.split(v[order],np.bincount(u,minlength=N).cumsum()[:-1])
        history=[np.concatenate([a,b]) for a,b in zip(history,chunks)]
        if prepare:
            times=[np.concatenate([a,b]) for a,b in zip(times,np.split(t[order],np.bincount(u,minlength=N).cumsum()[:-1]))]


class Slate:
    def __init__(self,d,s,users,fast,rule,off,truth,heat,features,p,mask,logits):
        self.day,self.seed,self.users,self.fast,self.rule=d,s,users,fast,rule
        self.off,self.truth,self.heat=off,truth,heat
        valid=torch.as_tensor(mask,device=logits.device)
        self.mask=~valid
        self.prior=torch.as_tensor(p,dtype=torch.float32,device=logits.device)
        self.tower=logits
        zp,sp=standard(self.prior,valid)
        zt,st=standard(logits,valid)
        self.ratio=sp/st
        def gap(z):
            first=z.masked_fill(self.mask,-torch.inf).topk(2,1).values
            return first[:,0]-first[:,1]
        extra=torch.stack([sp[:,0],st[:,0],(zp*zt).sum(1)/valid.sum(1),gap(zp),gap(zt)],1)
        self.x=np.column_stack([*features,extra.cpu().numpy()])
        assert np.isfinite(self.x).all()

    def pool(self,kind,weights):
        w=torch.as_tensor(weights,dtype=torch.float32,device=self.tower.device).reshape(-1,1)
        if kind=='z':
            w=w*self.ratio
        raw=self.tower+self.prior/w
        hot=self.fast[raw.masked_fill_(self.mask,-torch.inf).topk(100,dim=1).indices.cpu().numpy()]
        return score([self.rule,hot],self.off,self.truth,3,emit=True)

    def grid(self,kind):
        arrays=[self.pool(kind,w) for w in GRID]
        return np.stack([a[:,:3] for a,_ in arrays],1),np.stack([p for _,p in arrays],1)


def develop():
    assert not LOCK.exists(),'selection already locked'
    train_x=[]
    rewards={k:[] for k in ('raw','z')}
    val={}
    for slate in replay(FIT):
        train_x.append(slate.x)
        for kind in rewards:
            y,_=slate.grid(kind)
            rewards[kind].append(utility(y))
        print('fit',slate.day,slate.seed,flush=True)
    gates={f'{k}_gate_{r}':fit_gate(np.concatenate(train_x),np.concatenate(v),r)
           for k,v in rewards.items() for r in REG}
    for slate in replay(TUNE):
        metrics={}
        for k in rewards:
            y,_=slate.grid(k)
            for j,w in enumerate(GRID):
                metrics[f'{k}_{w}']=y[:,j].mean(0).tolist()
            for name,g in gates.items():
                if name.startswith(k):
                    metrics[name]=y[np.arange(len(y)),choose(slate.x,g)].mean(0).tolist()
        val[f'{slate.day}_{slate.seed}']=metrics
        print('tune',slate.day,slate.seed,flush=True)
    mean={k:np.mean([m[k] for m in val.values()],0).tolist() for k in metrics}
    families=['raw','z','raw_gate','z_gate']
    best={k:max((a for a in mean if a.rsplit('_',1)[0]==k),key=lambda a:utility(np.array(mean[a]))) for k in families}
    winner=max(best.values(),key=lambda a:utility(np.array(mean[a])))
    result=dict(fit=FIT,tune=TUNE,test=TEST,grid=GRID,reg=REG,features=FEATURES,scale=SCALE.tolist(),
                gates=gates,val=val,mean=mean,best=best,winner=winner)
    LOCK.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(best,winner,hashlib.sha256(LOCK.read_bytes()).hexdigest())


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.24)
    with torch.inference_mode():
        develop()
