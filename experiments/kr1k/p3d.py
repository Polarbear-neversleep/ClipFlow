"""Rolling-window experiment. Every expanded run has two predeclared endpoints."""
import sys
import json
import math
import time
import numpy as np
import torch
from experiments.kr1k.p3c import get, TRAIN, WINDOWS, SEEDS, Rank, stats, metrics, ROOT
from experiments.kr1k.p3_models import Ranker

DEST=ROOT/'d'
RECIPES={'din':(32,3,.002),'long':(128,5,.001)}
def dates(w,length):
    end=TRAIN[w][-1]
    assert length in (4,7,14)
    return list(range(end-length+1,end+1))


def pack(w,s,length):
    tr,meta=get(dates(w,length),s)
    va,targets=get(WINDOWS[w],s)
    mu=tr[3].mean((0,1))
    sd=tr[3].std((0,1)).clamp_min(.001)
    for a in [tr,va]:
        a[3]=((a[3]-mu)/sd).clamp(-8,8)
        a[2]=a[2][:,:50].contiguous()
        a[4]=a[4][:,:50].contiguous()
    return tr,meta,va,targets,mu,sd


def loss(z,y):
    mass=y.sum(1)
    return (-(z.log_softmax(1)*y).sum(1)/mass.clamp_min(1)).sum()/(mass>0).sum().clamp_min(1)


def train(w,s,length,kind,data,model_fn=None,recipe=None,aux=None):
    tr,meta,va,targets,mu,sd=data
    prefix=DEST/f'{w}_{s}_{length}_{kind}'
    if prefix.with_suffix('.json').exists():
        return
    start=time.monotonic()
    bs,epochs,lr=recipe or RECIPES[kind]
    cap=epochs*math.ceil(sum(len(y) for _,y,_,_ in meta[-4:])/bs)
    total=epochs*math.ceil(len(tr[0])/bs)
    torch.manual_seed(s)
    gen=torch.Generator().manual_seed(s)
    if model_fn:
        m=model_fn()
    else:
        m=Ranker('no_prior',15) if kind=='din' else Rank('long',60,4,2)
    m=m.cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True)
    def score(a,ix):
        u,i,h,x,t=[v[ix] for v in a[:-1]]
        if kind=='din':
            return m(u,i,h,torch.nn.functional.pad(x,(3,0)))[:,:,0]
        return m(u,i,h,x,t)
    step=0
    seen=torch.zeros(len(tr[0]),device='cuda',dtype=torch.bool)
    report=dict(days=dates(w,length),recipe=[bs,epochs,lr],cap=cap,total=total,
                training=[[day,len(y),int((y.sum(1)>0).sum()),int(y.sum())] for day,y,_,_ in meta],
                params=sum(p.numel() for p in m.parameters()),loss=[],scores={})
    torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        losses=[]
        for ix in torch.randperm(len(tr[0]),generator=gen).cuda().split(bs):
            seen[ix]=True
            z=score(tr,ix)
            value=loss(z,tr[-1][ix])
            if aux is not None:
                value=value+.2*aux(z,tr[-1][ix],ix)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            losses.append(value.detach())
            step+=1
            if step not in (cap,total):
                continue
            m.eval()
            with torch.inference_mode():
                pred=torch.cat([score(va,slice(j,j+bs)) for j in range(0,len(va[0]),bs)]).cpu().numpy()
            assert np.isfinite(pred).all()
            key='full' if step==total else 'cap'
            report[key+'_seen']=int(seen.sum())
            dest=str(prefix)+'_'+key
            np.savez(dest+'.npz',scores=pred,users=va[0].cpu().numpy())
            torch.save(dict(state=m.state_dict(),mu=mu,sd=sd),dest+'.pt')
            daily={}
            off=0
            for day,y,new,size in targets:
                order=np.argsort(-pred[off:off+len(y)],axis=1,kind='stable')
                daily[day]=stats(metrics(order,y,new,size))
                off+=len(y)
            report['scores'][key]=daily
            print(prefix.name,key,step,np.round(np.mean(list(daily.values()),0)[:2],7),flush=True)
            m.train()
            if aux is not None and step==cap:
                break
        report['loss'].append(float(torch.stack(losses).mean()))
        if aux is not None and step==cap:
            report.update(aux=aux.audit,total=cap)
            break
    assert step==report['total']
    report.update(seconds=time.monotonic()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    prefix.with_suffix('.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.set_float32_matmul_precision('high')
    for n in (4,7,14):
        for window in TRAIN:
            for seed in SEEDS:
                data=pack(window,seed,n)
                for name in sys.argv[1:] or list(RECIPES):
                    train(window,seed,n,name,data)
