"""Multiday model selection on fixed 27K lists. No May scores during development."""
import gc,sys,time,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import clipflow.ranking.fine.baseline as p
import clipflow.ranking.fine.hyformer as h
from clipflow.ranking.fine.hybrid import Hybrid,loss
from clipflow.data.slates import P,TRAIN,VAL,HOLD,SEEDS,FIELDS

OUT=P/'p6'
TR=TRAIN[:5]
VA=TRAIN[5:]+VAL
KINDS=('din','long','hy')
GRID={f'{name}{n}':(n,lr) for name,lr in [('fast',.001),('slow',.0003)] for n in (50,100,200)}
GRID.update(cos=(50,.001),warm=(50,.001))
STRUCT=['shallow','deep','wide','one_query','no_mix','no_pool','no_decode','no_time','pool_only','no_encoder']
ARMS=[(k,a) for k in KINDS for a in GRID]+[('hy',a) for a in STRUCT]
EPOCHS=3
assert max(TR)<min(VA)<max(VA)<min(HOLD)

def spec(a):
    assert a in GRID or a in STRUCT
    return GRID.get(a,GRID['slow50'])

def rate(a,j,total):
    peak=spec(a)[1]
    if a not in ('cos','warm'):return peak
    start=int(.1*total) if a=='warm' else 0
    if j<start:return peak*(j+1)/start
    return peak*(.1+.9*(1+math.cos(math.pi*(j-start)/(total-1-start)))/2)

class Wide(Hybrid):
    def __init__(self,n):
        # HyFormer uses a module-wide width in construction and decoding.
        # Keep the same ten slots and four heads, double the token channels.
        super().__init__(n,'base')
        self.tag=nn.Embedding(128,60,padding_idx=0)
        self.duration=nn.Embedding(10,20,padding_idx=0)
        self.person=nn.Embedding(p.N,80)
        self.match=nn.Linear(len(FIELDS)-7,80)
        self.head=nn.Sequential(nn.LayerNorm(800),nn.Linear(800,160),nn.SiLU(),nn.Linear(160,1))

class Bypass(nn.Module):
    def forward(self,x,**kwargs):
        return x

def bypass_decode(hist,q,valid):
    return hist,q*valid.any(1)[:,None,None,None]

def make(k,a):
    n,_=spec(a)
    if k!='hy':return p.net(k)
    if a=='wide':
        old=h.D
        try:
            h.D=80
            m=Wide(n)
        finally:
            h.D=old
    else:
        m=Hybrid(n,'base')
        if a=='shallow':m.layers=m.layers[:1]
        if a=='deep':m.layers.append(h.Layer())
        if a in ('one_query','no_mix','no_pool','no_decode'):m.mode=a
        for layer in m.layers:
            if a=='no_encoder':layer.encoder=Bypass()
            if a=='pool_only':layer.decode=bypass_decode
    return m.cuda()

def arrays(raw,mu,sd):
    p.DEPTH=200
    return p.batches(raw,mu,sd)

def adapt(data,k,a):
    u,i,hist,x,t,y=data
    n,_=spec(a)
    hist,t=hist[:,:n],t[:,:n]
    if a=='no_time':t=torch.zeros_like(t)
    if k=='hy':
        hist=nn.functional.pad(hist,(0,0,0,2))
        t=nn.functional.pad(t,(0,2))
    return u,i,hist,x,t,y

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

@torch.no_grad()
def predict(m,data):
    m.eval()
    z=torch.cat([m(*(v[j:j+128].cuda() for v in data[:-1]))
                 for j in range(0,len(data[0]),128)]).float().cpu().numpy()
    assert np.isfinite(z).all()
    return z

def setup():
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.backends.cuda.matmul.allow_tf32=True
    # Avoid fused eval-only Transformer path with different padding semantics.
    torch.backends.mha.set_fastpath_enabled(False)

def run(k,a,s,raw,dev,mu,sd):
    tag=f'{k}_{a}_{s}'
    torch.manual_seed(s)
    gen=torch.Generator().manual_seed(s)
    torch.cuda.reset_peak_memory_stats()
    m=make(k,a)
    n,lr=spec(a)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True)
    tr=adapt(raw,k,a)
    va=[(adapt(data,k,a),size) for data,size in dev]
    batches=math.ceil(len(tr[0])/128)
    log=dict(kind=k,arm=a,seed=s,train=TR,val=VA,lr=lr,depth=n,params=sum(v.numel() for v in m.parameters()),
             steps=batches*EPOCHS,curve=[],loss=[],hashes=[],data_hash=digest(P/'audit.json'))
    start=time.monotonic()
    print('begin',tag)
    for ep in range(EPOCHS):
        m.train()
        vals=[]
        for j,idx in enumerate(torch.randperm(len(tr[0]),generator=gen).split(128)):
            opt.param_groups[0]['lr']=rate(a,ep*batches+j,EPOCHS*batches)
            *inputs,y=[v[idx].cuda() for v in tr]
            value=loss(m(*inputs),y,'base')
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            vals.append(value.detach())
        curve=[]
        for data,size in va:
            z=predict(m,data)
            curve.append(p.metrics(data[-1].numpy(),size,np.argsort(-z,kind='stable')).mean(0).tolist())
        log['curve'].append(curve)
        log['loss'].append(torch.stack(vals).mean().item())
        ck=OUT/f'{tag}_{ep}.pt'
        torch.save((m.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),ck)
        log['hashes'].append(digest(ck))
        print(tag,ep+1,np.mean(curve,0).tolist(),round(time.monotonic()-start))
    log['peak']=torch.cuda.max_memory_allocated()/2**20
    log['seconds']=time.monotonic()-start
    (OUT/f'{tag}.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print('done',tag,log['peak'])

def jobs(tasks):
    OUT.mkdir(exist_ok=True)
    setup()
    p.TRAIN=TR
    for s in SEEDS:
        todo=[(k,a) for k,a in (x.split(':') for x in tasks) if not (OUT/f'{k}_{a}_{s}.json').exists()]
        if not todo:continue
        tr=p.training(s)
        mu=tr['x'].mean((0,1),dtype=np.float64).astype('f')
        sd=tr['x'].std((0,1),dtype=np.float64).clip(.001).astype('f')
        raw=arrays(tr,mu,sd)
        del tr
        dev=[]
        for d in VA:
            v=p.load(d,s)
            dev.append((arrays(v,mu,sd),v['size']))
        del v
        for k,a in todo:
            assert (k,a) in ARMS
            gc.collect()
            torch.cuda.empty_cache()
            while torch.cuda.mem_get_info()[0]<3200*2**20:
                print('waiting',k,a)
                time.sleep(25)
            run(k,a,s,raw,dev,mu,sd)
        del raw,dev

if __name__=='__main__':
    jobs(sys.argv[1:])
