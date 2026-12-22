"""P3e: temporal early stopping and context ablation. No outer-day selection."""
import sys
import math
import json
import torch
import numpy as np
from experiments.kr1k.p3c import get, Rank, ROOT, stats, metrics, WINDOWS, SEEDS
from experiments.kr1k.p3d import dates, loss

OUT=ROOT/'e'
BS=128
WIDTH={'long':60,'din':64}
PLANS=('flat','cos','reg','both')
HIST={'h50':(50,1),'h100':(100,1),'h200':(200,1),'merge':(200,2)}

def factor(plan,i,total):
    if plan in ('cos','both'):
        return .1+.9*(1+math.cos(math.pi*i/max(1,total-1)))/2
    return 1.


def packs(w,s,tune):
    ds=dates(w,14) if w!='early' else list(range(20220412,20220422))
    a=ds[:-2] if tune else ds
    b=ds[-2:] if tune else ([20220422,20220423] if w=='early' else WINDOWS[w])
    assert max(a)<min(b)
    train,_=get(a,s)
    val,meta=get(b,s)
    mu=train[3].mean((0,1))
    sd=train[3].std((0,1)).clamp_min(.001)
    for pack in (train,val):
        pack[3]=((pack[3]-mu)/sd).clamp(-8,8)
    return train,val,meta,mu,sd


def config(w,k,out=None,plans=None):
    trials=[json.loads(((out or OUT)/f'{w}_42_{k}_{plan}.json').read_text()) for plan in (plans or PLANS)]
    return max(((r['plan'],point) for r in trials for point in r['curve']),
               key=lambda pair:(pair[1]['n'],-pair[1]['fraction']))


def fit(data,w,s,k,mode,*,out=None,plans=None,length=None,model_factory=None,
        objective=None,policy=None):
    out=out or OUT
    plans=plans or PLANS
    path=out/f'{w}_{s}_{k}_{mode}'
    if path.with_suffix('.json').exists():
        return
    train,val,meta,mu,sd=data
    # An explicitly fixed training policy is always a refit, even if the
    # experiment label also occurs in a hyperparameter search grid.
    tune=policy is None and mode in plans
    batches=math.ceil(len(train[0])/BS)
    if policy is not None:
        plan,fraction=policy
        stop=round(fraction*batches)
    elif mode in ('selected','transfer','flag','cross','shuffle'):
        plan,chosen=config(w,k,out,plans)
        stop=round(chosen['fraction']*batches)
    else:
        plan=mode if tune else 'flat'
        stop=3*batches if tune else (145 if w=='may' else 140)
    n,merge=HIST.get(mode,(200 if mode=='transfer' else 50,1))
    n=length or n
    lr={'slow':.0005,'fast':.002}.get(plan,.001)
    torch.manual_seed(s)
    gen=torch.Generator().manual_seed(s)
    m=(model_factory(k) if model_factory else Rank(k,WIDTH[k],4,2,merge)).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.1 if plan in ('reg','both') else .01,fused=True)
    curve=[]
    step=0
    checkpoints={round(batches*j/2):j/2 for j in range(1,7)}
    def score(a,ix):
        x=a[3][ix]
        if m.training and plan in ('reg','both'):
            x=torch.cat([torch.nn.functional.dropout(x[...,:12],p=.1),x[...,12:]],-1)
        return m(a[0][ix],a[1][ix],a[2][ix,:n],x,a[4][ix,:n])
    torch.cuda.reset_peak_memory_stats()
    losses=[]
    while step<stop:
        for ix in torch.randperm(len(train[0]),generator=gen).cuda().split(BS):
            opt.param_groups[0]['lr']=lr*factor(plan,step,3*batches)
            z=(objective or loss)(score(train,ix),train[-1][ix])
            opt.zero_grad(set_to_none=True)
            z.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            losses.append(z.detach())
            step+=1
            if step==stop or (tune and step in checkpoints):
                m.eval()
                with torch.inference_mode():
                    pred=torch.cat([score(val,slice(j,j+BS)) for j in range(0,len(val[0]),BS)]).cpu().numpy()
                assert np.isfinite(pred).all()
                daily={}
                off=0
                for day,y,new,size in meta:
                    order=np.argsort(-pred[off:off+len(y)],axis=1,kind='stable')
                    daily[day]=stats(metrics(order,y,new,size))
                    off+=len(y)
                curve.append(dict(step=step,fraction=checkpoints.get(step,step/batches),daily=daily,
                    n=float(np.mean(list(daily.values()),0)[1]),loss=float(torch.stack(losses).mean())))
                losses=[]
                m.train()
            if step==stop:
                break
    if not tune:
        np.savez(path.with_suffix('.npz'),users=val[0].cpu().numpy(),scores=pred)
        torch.save(dict(state=m.state_dict(),mu=mu,sd=sd),path.with_suffix('.pt'))
    result=dict(plan=plan,length=n,merge=merge,curve=curve,peakMB=torch.cuda.max_memory_allocated()/1e6)
    path.with_suffix('.json').write_text(json.dumps(result,allow_nan=False))
    print(path.name,plan,stop,round(curve[-1]['n'],6),round(result['peakMB']),flush=True)


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.set_float32_matmul_precision('high')
    OUT.mkdir(exist_ok=True)
    k=sys.argv[1]
    for w in (sys.argv[2:] or ['april','may','early']):
        data=packs(w,42,True)
        for mode in PLANS:
            fit(data,w,42,k,mode)
        for seed in SEEDS:
            data=packs(w,seed,False)
            for mode in ['selected','h50','h100','h200','transfer']+(['merge'] if k=='long' else []):
                fit(data,w,seed,k,mode)
