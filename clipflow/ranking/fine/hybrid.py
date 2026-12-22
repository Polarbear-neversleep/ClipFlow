"""Matched P5 revival. Never open May labels for search."""
import json,time,sys,hashlib,gc
import numpy as np
import torch
from torch import nn
import clipflow.ranking.fine.baseline as p
from clipflow.ranking.fine.hyformer import HyFormer,D
from clipflow.ranking.fine.rankers import Rank
from clipflow.data.slates import P,TRAIN,VAL,SEEDS,FIELDS
R=P/'revive'
FAMILIES=['din','long','one','hstu','hy']
GRID={'base':(50,.001),'slow':(50,.0003),'length':(100,.001)}
EXTRA=['multi','plain','bits','click','like','dual']
class Hybrid(HyFormer):
    def __init__(self,n,arm):
        super().__init__('best' if arm=='multi' else 'single')
        self.person=nn.Embedding(p.N,D)
        self.match=nn.Linear(len(FIELDS)-7,D)
        self.lengths=(n,25,10) if arm=='multi' else (n,1,1)
        if arm in ('plain','bits'):
            self.feedback=nn.Linear(3,D,bias=False)
            nn.init.zeros_(self.feedback.weight)
            self.register_buffer('codes',((torch.arange(8)[:,None]&torch.tensor([1,2,4]))>0).float()*(arm=='bits'))
    def history_token(self,items,bins,j):
        x=super().history_token(items,bins,j)
        if hasattr(self,'feedback'):
            x=x+self.feedback(self.codes[items[...,2].long()])
        return x

def make(k,a):
    n,lr=GRID.get(a,GRID['base'])
    if k=='hy':
        return Hybrid(n,a).cuda()
    m=p.net(k)
    if a in ('click','like','dual'):
        head=m.readout[-1]
        out=nn.Linear(head.in_features,3).cuda()
        with torch.no_grad():
            out.weight[0].copy_(head.weight[0])
            out.bias[0].copy_(head.bias[0])
        m.readout[-1]=out
    return m

def dataset(raw,mu,sd,k,a):
    n=GRID.get(a,GRID['base'])[0]
    p.DEPTH=n
    if a in EXTRA:
        from experiments.kr27k.p5r_extra import convert
        raw=convert(raw,a)
        p.DEPTH=raw['h'].shape[1] if k=='hy' else n
    data=p.batches(raw,mu,sd)
    if k=='hy' and a!='multi':
        data[2]=nn.functional.pad(data[2],(0,0,0,2))
        data[4]=nn.functional.pad(data[4],(0,2))
    return data

def loss(z,y,a):
    if z.ndim==2:
        return (-(z.log_softmax(1)*y).sum(1)/y.sum(1)).mean()
    mass=y.sum(1)
    ce=-(z.log_softmax(1)*y).sum(1)/mass.clamp_min(1)
    v=ce.sum(0)/(mass>0).sum(0).clamp_min(1)
    return v[0]+(.2*v[1] if a!='like' else 0)+(.1*v[2] if a!='click' else 0)

def run(k,a,s,tr,va,mu,sd):
    tag=f'{k}_{a}_{s}'
    path=R/tag
    n,lr=GRID.get(a,GRID['base'])
    torch.manual_seed(s)
    gen=torch.Generator().manual_seed(s)
    torch.cuda.reset_peak_memory_stats()
    m=make(k,a)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True)
    data=dataset(tr,mu,sd,k,a)
    val=dataset(va,mu,sd,k,a)
    log=dict(kind=k,arm=a,seed=s,lr=lr,n=n,params=sum(v.numel() for v in m.parameters()),curve=[],loss=[])
    start=time.monotonic()
    print('begin',tag)
    for ep in range(1,4):
        m.train()
        vals=[]
        for j,idx in enumerate(torch.randperm(len(data[0]),generator=gen).split(128)):
            *inputs,y=[v[idx].cuda() for v in data]
            value=loss(m(*inputs),y,a)
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            vals.append(value.detach())
            if j%450==0:
                print(tag,ep,j,value.item(),int(time.monotonic()-start))
        z=p.predict(m,val)
        if z.ndim==3:z=z[:,:,0]
        assert np.isfinite(z).all()
        curve=p.metrics(va['y'],va['size'],np.argsort(-z,kind='stable')).mean(0).tolist()
        log['curve'].append(curve)
        log['loss'].append(torch.stack(vals).mean().item())
        print(tag,ep,curve,round(time.monotonic()-start))
        if 'best' not in log or curve[2]>log['best']:
            log.update(best=curve[2],step=ep)
            torch.save((m.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),path.with_suffix('.pt'))
            np.save(path.with_suffix('.npy'),z)
    log['peak']=torch.cuda.max_memory_allocated()/2**20
    log['seconds']=time.monotonic()-start
    log['sha256']=hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()
    path.with_suffix('.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print('done',tag,log['step'],log['peak'])

def jobs(args):
    R.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.145)
    for s in SEEDS:
        todo=[(k,a) for k,a in (x.split(':') for x in args) if not (R/f'{k}_{a}_{s}.json').exists()]
        if not todo:continue
        tr=p.training(s)
        va=p.load(VAL[0],s)
        mu=tr['x'].mean((0,1),dtype=np.float64).astype('f')
        sd=tr['x'].std((0,1),dtype=np.float64).clip(.001).astype('f')
        if any(a in EXTRA for k,a in todo):
            from experiments.kr27k.p5r_extra import attach
            attach(tr,TRAIN,s,True)
            attach(va,VAL,s,False)
        for k,a in todo:
            gc.collect()
            torch.cuda.empty_cache()
            while torch.cuda.mem_get_info()[0]<3300*2**20:
                print('waiting for GPU',k,a)
                time.sleep(30)
            run(k,a,s,tr,va,mu,sd)
        del tr,va

if __name__=='__main__':
    jobs(sys.argv[1:])
