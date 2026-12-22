"""Fixed budget and temporal inner-validation search on frozen P3b packs."""
import json
import sys
import time
import numpy as np
import torch
from experiments.kr1k.p3b import rows, ROOT, TRAIN, WINDOWS, SEEDS
from experiments.kr1k.p3c_time import C
from clipflow.ranking.fine.rankers import Rank
from experiments.kr1k.p3_eval import metrics, stats

KINDS={'din':64,'one':40,'long':60,'hstu':60}
# width, heads, layers, events, lr, elapsed time, merge factor
GRID=[(32,4,2,50,.001,1,1),(64,4,2,50,.001,1,1),
      (64,4,2,50,.0003,1,1),(64,4,2,50,.001,0,1),
      (64,4,4,100,.0005,1,1),(128,8,2,50,.0005,1,1),
      (64,4,2,200,.001,1,1),(64,4,2,200,.0003,1,2)]
BATCH=128


def get(days,s):
    u,i,h,x,y=rows(days,s)
    age=[]
    meta=[]
    for d in days:
        with np.load(ROOT/f'day_{d}_{s}.npz') as f:
            age.append(np.load(C/f'age{d}.npy')[f['users']])
            meta.append((d,f['y'][:,:,0],f['new'],f['size']))
    return [a.cuda() for a in (u,i,h,x[:,:,3:],torch.from_numpy(np.concatenate(age)),y[:,:,0])],meta


def packs(w,s,tune):
    tr=TRAIN[w]
    train,_=get(tr[:-1] if tune else tr,s)
    val,meta=get(tr[-1:] if tune else WINDOWS[w],s)
    mu=train[3].mean((0,1))
    sd=train[3].std((0,1)).clamp_min(.001)
    for a in (train,val):
        a[3]=((a[3]-mu)/sd).clamp(-8,8)
    return train,val,meta,mu,sd


def run(pack,k,config,epochs,s,path,tune,absolute=True,relative=True):
    train,val,meta,mu,sd=pack
    d,heads,layers,n,lr,timed,merge=config
    torch.manual_seed(s)
    gen=torch.Generator().manual_seed(s)
    m=Rank(k,d,heads,layers,merge if k=='long' else 1,absolute,relative).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True)
    curve=[]
    best=-1
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    def score(a,j):
        age=a[4][j,:n]
        return m(a[0][j],a[1][j],a[2][j,:n],a[3][j],age if timed else age*0)
    for ep in range(1,epochs+1):
        m.train()
        losses=[]
        for ix in torch.randperm(len(train[0]),generator=gen).cuda().split(BATCH):
            z=score(train,ix)
            y=train[-1][ix]
            mass=y.sum(1)
            loss=(-(z.log_softmax(1)*y).sum(1)/mass.clamp_min(1)).sum()/(mass>0).sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            losses.append(loss.detach())
        entry={'epoch':ep,'loss':float(torch.stack(losses).mean())}
        curve.append(entry)
        if not tune and ep!=epochs:
            continue
        m.eval()
        with torch.inference_mode():
            pred=torch.cat([score(val,slice(j,j+BATCH)) for j in range(0,len(val[0]),BATCH)]).cpu().numpy()
        assert np.isfinite(pred).all() and np.isfinite(entry['loss'])
        off=0
        daily={}
        for day,y,new,size in meta:
            order=np.argsort(-pred[off:off+len(y)],axis=1,kind='stable')
            daily[day]=stats(metrics(order,y,new,size))
            off+=len(y)
        entry['daily']=daily
        value=np.mean([a[1] for a in daily.values()])
        if value>best:
            best=value
            chosen=ep
        if ep-chosen>=4:
            break
    result=dict(config=config,params=sum(p.numel() for p in m.parameters()),best=best,epoch=chosen,
                curve=curve,seconds=time.monotonic()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    if not tune:
        torch.save(dict(state=m.state_dict(),mu=mu,sd=sd,config=config,
                        absolute=absolute,relative=relative),path.with_suffix('.pt'))
        np.savez(path.with_suffix('.npz'),scores=pred,users=val[0].cpu().numpy())
    result.update(absolute=absolute and bool(timed),relative=relative and bool(timed) and k=='hstu')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(path)
    print(path.stem,chosen,round(best,6),result['params'],round(result['seconds'],1),round(result['peakMB']),flush=True)


def main(stage):
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.set_float32_matmul_precision('high')
    for w in TRAIN:
        for s in ([42] if stage=='tune' else SEEDS):
            pack=packs(w,s,stage=='tune')
            for j in (range(len(GRID)) if stage=='tune' else [0]):
                for k,d in KINDS.items():
                    path=C/f'{stage}_{w}_{s}_{k}_{j}.json'
                    if path.exists():
                        continue
                    if stage=='fixed':
                        cfg,epochs=(d,4,2,50,.001,1,1),5
                    elif stage=='tune':
                        cfg,epochs=GRID[j],20
                    else:
                        trials=[json.loads((C/f'tune_{w}_42_{k}_{i}.json').read_text()) for i in range(len(GRID))]
                        win=max(trials,key=lambda t:t['best'])
                        cfg,epochs=win['config'],win['epoch']
                    run(pack,k,cfg,epochs,s,path,stage=='tune')


if __name__=='__main__':
    for stage in sys.argv[1:]:
        assert stage in ('fixed','tune','refit')
        main(stage)
