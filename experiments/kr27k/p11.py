"""Forward-only coarse features, same ranker budget and explicit masked ablations."""
import json,time,sys,gc
import numpy as np
import torch
from torch import nn
from experiments.kr27k.p11_oof import Q,R,ROUTES,FIT,VA,HOLD,SEEDS,prior,digest
from clipflow.ranking.coarse.screen import take,load,attribution,P7,HASH
from clipflow.ranking.fine.hybrid import Hybrid,Rank,loss
from clipflow.ranking.fine.selection import Bypass,arrays,adapt,p,setup
FAMILIES=['lite','hy','din','long','one','hstu']
ARMS=['old','align','route']+FAMILIES
ROUTE_ARMS=['route']+[a+'_route' for a in FAMILIES[1:]]
EXTRA=ROUTE_ARMS[1:]+['score']
STEPS=540
EPOCHS=2

def features(x,r,extra,arm):
    # Same tensor width and initialization in every ablation.
    v=np.concatenate([x,r,extra],2)
    if arm in ('old','align'):v[...,23:]=0
    elif arm in ROUTE_ARMS:v[...,30:33]=0
    elif arm=='score':v[...,31:33]=0
    return v

def slab(k,s,d,old=False):
    assert d in FIT+VA+HOLD and k in ROUTES and s in SEEDS
    a=load(d,s)
    if old:
        assert d in FIT
        shape=a['y'].shape
        return {**a,'extra':np.zeros((*shape,4),'f'),'r':np.zeros((*shape,7),'B')}
    f=Q/f'{k}_{s}_{d}.npz'
    for _ in range(400):
        if f.exists():break
        time.sleep(5)
    with np.load(f) as z:
        assert z['days'].tolist()==prior(d)
        ck=(Q/str(d) if d in FIT else R)/f'{k}_{s}_3.model'
        assert str(z['sha'])==digest(ck)
        idx,extra=z['idx'],z['extra']
    assert (np.diff(idx,axis=1)>0).all() and idx.shape==a['y'].shape
    with np.load(R/f'{d}_{s}.npz') as b:
        assert (take(b['pool'],idx)>=0).all()
        np.testing.assert_array_equal(b['y'][:,:100],a['y'])
        out={name:take(b[name],idx) for name in ('i','y','x','r')}
    if d in HOLD:
        src=attribution(a,d)
        hot,rule,c,t=[out['r'][:,:,j]<=100 for j in range(4)]
        new=np.where(hot|((out['r'][:,:,1]>90)&rule),np.where(rule,np.where(out['r'][:,:,1]<=90,0,1),2),
                     2+c.astype(int)+2*t)
        out['source']=np.where(idx<100,take(src,idx.clip(max=99)),new)
        out['index']=idx
    return dict(**out,u=a['u'],h=a['h'],age=a['age'],size=a['size'],extra=extra)

def train_data(k,s,old):
    parts=[]
    for d in FIT:
        a=slab(k,s,d,old)
        hit=a['y'].any(1)
        parts.append({key:v[hit] for key,v in a.items() if key in ('u','i','h','age','x','r','extra','y')})
    return {key:np.concatenate([a[key] for a in parts]) for key in parts[0]}

def tensor(a,arm,mu=None,sd=None):
    x=features(a['x'],a['r'],a['extra'],arm)
    if mu is None:
        mu=x.mean((0,1),dtype=np.float64).astype('f')
        sd=x.std((0,1),dtype=np.float64).clip(.001).astype('f')
    data=arrays({**a,'x':x},mu,sd)
    return data,mu,sd

def model(arm,s):
    arm=arm.split('_')[0]
    torch.manual_seed(s)
    if arm in ('din','long','one','hstu'):
        m=Rank(arm,64,4,2)
        m.person=nn.Embedding(p.N,64)
        m.context=nn.Linear(34,64)
    else:
        m=Hybrid(200,'base')
        if arm!='hy':
            for layer in m.layers:layer.encoder=Bypass()
        if arm!='frozen':m.match=nn.Linear(34-7,40)
    return m

def prepare(data,arm):
    arm=arm.split('_')[0]
    return adapt(data,'hy' if arm in ('old','align','route','lite','hy','frozen','score') else arm,'slow200')

@torch.inference_mode()
def infer(m,data):
    m.eval()
    z=torch.cat([m(*(x[j:j+128].cuda() for x in data[:-1])) for j in range(0,len(data[0]),128)]).cpu().numpy()
    assert np.isfinite(z).all()
    return z

def tag(k,s,arm):
    return f'{k if arm!="old" else "common"}_{s}_{arm}'

def fit(k,s,arm,a,dev):
    name=tag(k,s,arm)
    path=Q/f'{name}.json'
    if path.exists():return
    assert arm in ARMS+EXTRA
    data,mu,sd=tensor(a,arm)
    data=prepare(data,arm)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m=model(arm,s).cuda()
    gen=torch.Generator().manual_seed(s)
    lr=.001 if arm.split('_')[0] in ('din','long','one','hstu') else .0003
    opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True)
    start=time.monotonic()
    log=dict(name=name,fit=FIT,val=VA,epochs=EPOCHS,steps=STEPS*EPOCHS,lr=lr,lists=len(data[0]),
             params=sum(t.numel() for t in m.parameters()),loss=[],inputs=[digest(Q/f'{k}_{s}_{d}.npz') for d in FIT+VA] if arm!='old' else [])
    print('start',name,len(data[0]),time.ctime())
    for ep in range(EPOCHS):
        m.train()
        vals=[]
        for j,idx in enumerate(torch.tensor_split(torch.randperm(len(data[0]),generator=gen),STEPS)):
            *inputs,y=[v[idx].cuda() for v in data]
            value=loss(m(*inputs),y,'base')
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            vals.append(value.detach())
            if j in (0,269):print(name,ep,j,value.item(),round(time.monotonic()-start,1))
        log['loss'].append(torch.stack(vals).mean().item())
        assert np.isfinite(log['loss'][-1])
    log['seconds']=time.monotonic()-start
    ck=Q/f'{name}.pt'
    torch.save((m.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),ck)
    log['sha']=digest(ck)
    log['peak']=torch.cuda.max_memory_allocated()/2**20
    if arm!='old':
        log['curve']=[]
        for v in dev:
            z=infer(m,prepare(tensor(v,arm,mu,sd)[0],arm))
            log['curve'].append(p.metrics(v['y'],v['size'],np.argsort(-z,kind='stable')).mean(0).tolist())
    print('done',name,log['seconds'],log['peak'],np.mean(log.get('curve',[0]),0),time.ctime())
    path.write_text(json.dumps(log,indent=2,allow_nan=False))

if __name__=='__main__':
    k,s=sys.argv[1],int(sys.argv[2])
    setup()
    torch.cuda.set_per_process_memory_fraction(.125)
    if 'old' in sys.argv[3:] and not (Q/f'{tag(k,s,"old")}.json').exists():
        fit(k,s,'old',train_data(k,s,True),[])
        gc.collect()
    jobs=[arm for arm in sys.argv[3:] if arm!='old' and not (Q/f'{tag(k,s,arm)}.json').exists()]
    if jobs:
        a=train_data(k,s,False)
        dev=[slab(k,s,d) for d in VA]
        for arm in jobs:fit(k,s,arm,a,dev)
