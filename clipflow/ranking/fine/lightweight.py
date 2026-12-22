"""Frozen 2 x 2 x 2 HyFormer experiment, candidate labels only in training."""
import json,sys,math,time
import numpy as np
import torch
from torch import nn
from clipflow.ranking.fine.selection import TR,VA,SEEDS,OUT,P,arrays,adapt,setup,p,digest,make,Bypass,predict,loss,EPOCHS
R=P/'p7'
ARMS=[f'{a}{b}{n}' for n in (100,200) for a in ('full','lite') for b in ('','like')]

def depth(name):
    assert name in ARMS
    return int(name[-3:])

def tag(name,s):
    if name.startswith('full') and 'like' not in name:
        return OUT/f'hy_slow{depth(name)}_{s}'
    return R/f'{name}_{s}'

def build(name,s):
    torch.manual_seed(s)
    model=make('hy',f'slow{depth(name)}')
    if name.startswith('lite'):
        for block in model.layers:block.encoder=Bypass()
    if 'like' in name:
        model.like=nn.Linear(model.head[-1].in_features,1).cuda()
    return model

def aux_loss(z,y):
    mass=y.sum(1)
    ce=-(z.log_softmax(1)*y).sum(1)/mass.clamp_min(1)
    return ce.sum()/(mass>0).sum().clamp_min(1)

def labels(s,tr):
    parts=[]
    checks=[]
    for d in TR:
        v=p.load(d,s)
        path=P/'revive'/f'label{d}_{s}.npy'
        extra=np.load(path)
        assert extra.shape==v['y'].shape+(2,) and extra.dtype==bool
        rows=v['y'].any(1)
        parts.append(extra[rows,:,1])
        checks.append((v['u'][rows],v['y'][rows]))
    for i,k in enumerate(('u','y')):
        np.testing.assert_array_equal(np.concatenate([q[i] for q in checks]),tr[k])
    return torch.from_numpy(np.concatenate(parts).astype('f'))

def train(name,s):
    path=tag(name,s)
    assert path.parent==R
    if path.with_suffix('.json').exists():return
    p.TRAIN=TR
    tr=p.training(s)
    likes=labels(s,tr)
    mu=tr['x'].mean((0,1),dtype=np.float64).astype('f')
    sd=tr['x'].std((0,1),dtype=np.float64).clip(.001).astype('f')
    def transform(a):
        return adapt(arrays(a,mu,sd),'hy',f'slow{depth(name)}')
    train_data=transform(tr)
    del tr
    dev=[]
    for d in VA:
        v=p.load(d,s)
        dev.append((transform(v),v['size']))
    del v
    while torch.cuda.mem_get_info()[0]<2700*2**20:
        print('waiting',name,s)
        time.sleep(20)
    torch.cuda.reset_peak_memory_stats()
    model=build(name,s)
    gen=torch.Generator().manual_seed(s)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,fused=True)
    log=dict(train=TR,val=VA,seed=s,arm=name,data_hash=digest(P/'audit.json'),hashes=[],curve=[],loss=[],
             params=sum(x.numel() for x in model.parameters()),steps=EPOCHS*math.ceil(len(likes)/128),
             lists=len(likes),likes=int(likes.sum()),like_lists=int(likes.any(1).sum()),overlap=int((likes*train_data[-1]).sum()))
    print('starting',log)
    start=time.monotonic()
    for ep in range(EPOCHS):
        model.train()
        vals=[]
        # Tap the last shared activation only while training. Main head is unchanged.
        cache=[]
        if hasattr(model,'like'):
            hook=model.head[-1].register_forward_pre_hook(lambda mod,args:cache.append(args[0]))
        for idx in torch.randperm(len(likes),generator=gen).split(128):
            *inputs,y=[v[idx].cuda() for v in train_data]
            z=model(*inputs)
            main=loss(z,y,'base')
            aux=aux_loss(model.like(cache.pop()).squeeze(-1),likes[idx].cuda()) if hasattr(model,'like') else main.new_zeros(())
            opt.zero_grad(set_to_none=True)
            (main+.1*aux).backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            vals.append(torch.stack([main.detach(),aux.detach()]))
        if hasattr(model,'like'):hook.remove()
        curve=[]
        for data,size in dev:
            pred=predict(model,data)
            curve.append(p.metrics(data[-1].numpy(),size,np.argsort(-pred,kind='stable')).mean(0).tolist())
        log['curve'].append(curve)
        log['loss'].append(torch.stack(vals).mean(0).tolist())
        ck=R/f'{name}_{s}_{ep}.pt'
        torch.save((model.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),ck)
        log['hashes'].append(digest(ck))
        print(name,s,ep,np.mean(curve,0).tolist(),round(time.monotonic()-start))
    log['peak']=torch.cuda.max_memory_allocated()/2**20
    log['seconds']=time.monotonic()-start
    path.with_suffix('.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print('done',name,s,log['peak'])

if __name__=='__main__':
    R.mkdir(exist_ok=True)
    setup()
    for s in SEEDS:
        train(sys.argv[1],s)
        torch.cuda.empty_cache()
