"""Sequential P8 selection on April only. P7 matched epoch two is primary."""
import time,sys,json,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from clipflow.ranking.fine.lightweight import R as OLD,P,p,TR,VA,SEEDS,setup,digest,build,adapt,arrays,loss,predict
from experiments.kr27k.p6_eval import wait_until
R=P/'p8'
GROUPS={'time':['fixed','bucket','relative'],'loss':['rank20','lambda20','lambda50','edge20'],
        'source':['source','random_source','source_gate']}
BASE='lite200'
def path(key,s):
    return (OLD if key==BASE else R)/f'{key}_{s}'

class TimeBias(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode!='fixed':
            self.table=nn.Parameter(torch.zeros(24,4))
    def forward(self,t,valid):
        age=t.float()
        if self.mode=='fixed':
            return (-math.log(2)*age/86400)[:,None,None,:]
        if self.mode=='relative':
            span=age.masked_fill(~valid,0).amax(1,keepdim=True).clamp_min(1)
            ids=(age/span*23).long().clamp(0,23)
        else:
            ids=age.clamp_min(1).log2().long().clamp(0,23)
        return (10*F.embedding(ids,self.table)).transpose(1,2)[:,:,None,:]

def objective(z,y,mode):
    ce=loss(z,y,'base')
    if mode=='ce':return ce
    ranks=z.detach().argsort(dim=1,descending=True,stable=True).argsort(dim=1)
    gain=(ranks<10).float()
    if mode.startswith('lambda'):gain=gain/torch.log2(2+ranks.float())
    pairs=(y[:,:,None]>y[:,None,:])
    weights=pairs.float() if mode=='rank20' else pairs*(gain[:,:,None]-gain[:,None,:]).abs()
    mass=weights.sum((1,2))
    pair=(F.softplus(z[:,None,:]-z[:,:,None])*weights).sum((1,2))/mass.clamp_min(1e-8)
    alpha=.5 if mode=='lambda50' else .2
    return (1-alpha)*ce+alpha*pair.sum()/(mass>0).sum().clamp_min(1)

def model(cfg,s):
    m=build(BASE,s)
    if cfg['time']!='off':m.time_bias=TimeBias(cfg['time']).cuda()
    if cfg.get('source','off')!='off' or cfg.get('task','off')!='off':
        from experiments.kr27k.p8_extensions import extend
        m=extend(m,cfg)
    return m

def prep(v,mu,sd):
    return adapt(arrays(v,mu,sd),'hy','slow200')

def run(key,cfg,s):
    f=path(key,s)
    if f.with_suffix('.json').exists():return
    p.TRAIN=TR
    tr=p.training(s)
    mu=tr['x'].mean((0,1),dtype=np.float64).astype('f')
    sd=tr['x'].std((0,1),dtype=np.float64).clip(.001).astype('f')
    train=prep(tr,mu,sd)
    aux=None
    if cfg.get('task','off')!='off':
        from clipflow.ranking.fine.lightweight import labels
        aux=labels(s,tr)
    del tr
    dev=[]
    for d in VA:
        v=p.load(d,s)
        dev.append((prep(v,mu,sd),v['size']))
    del v
    while torch.cuda.mem_get_info()[0]<2300*2**20:
        print('waiting',key,s)
        time.sleep(20)
    torch.cuda.reset_peak_memory_stats()
    m=model(cfg,s)
    gen=torch.Generator().manual_seed(s)
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,fused=True)
    log=dict(key=key,config=cfg,seed=s,train=TR,val=VA,params=sum(x.numel() for x in m.parameters()),
        data_hash=digest(P/'audit.json'),steps=3*math.ceil(len(train[0])/128),hashes=[],curve=[],loss=[])
    print('begin',key,s,cfg)
    start=time.monotonic()
    for ep in range(3):
        m.train()
        vals=[]
        for idx in torch.randperm(len(train[0]),generator=gen).split(128):
            *inputs,y=[v[idx].cuda() for v in train]
            z=m(*inputs)
            if aux is not None:
                z,likes=z
            value=objective(z,y,cfg['loss'])
            if aux is not None:
                from clipflow.ranking.fine.lightweight import aux_loss
                if not cfg['task'].endswith('_only'):
                    value=value+.1*aux_loss(likes,aux[idx].cuda())
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5.)
            opt.step()
            vals.append(value.detach())
        curve=[]
        for data,size in dev:
            z=predict(m,data)
            curve.append(p.metrics(data[-1].numpy(),size,np.argsort(-z,kind='stable')).mean(0).tolist())
        log['curve'].append(curve)
        log['loss'].append(torch.stack(vals).mean().item())
        ck=R/f'{key}_{s}_{ep}.pt'
        torch.save((m.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),ck)
        log['hashes'].append(digest(ck))
        print(key,s,ep+1,np.mean(curve,0).tolist(),round(time.monotonic()-start))
    log['peak']=torch.cuda.max_memory_allocated()/2**20
    log['seconds']=time.monotonic()-start
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(log,indent=2,allow_nan=False))
    tmp.replace(f.with_suffix('.json'))
    print('done',key,s,log['peak'])

def select(parent,arms):
    rows={}
    for k in [parent,*arms]:
        pair=[json.loads(path(k,s).with_suffix('.json').read_text()) for s in SEEDS]
        assert all(r['data_hash']==digest(P/'audit.json') and r['train']==TR and r['val']==VA for r in pair)
        mean=np.mean([r['curve'] for r in pair],axis=(0,2))
        rows[k]=mean.tolist()
    r,n=rows[parent][1][1:]
    eligible=[k for k in arms if k!='random_source' and rows[k][1][1]>=r and rows[k][1][2]>n]
    winner=max([parent,*eligible],key=lambda k:rows[k][1][2])
    return dict(parent=parent,winner=winner,validation=rows)

def stage(group,idx,parent,config):
    keys=GROUPS[group]
    if idx<len(keys):
        key=keys[idx]
        for s in SEEDS:
            run(key,dict(config,**{group:key}),s)
            torch.cuda.empty_cache()
    target=R/f'lock_{group}.json'
    if idx==0:
        wait_until(lambda:all(path(k,s).with_suffix('.json').exists() for s in SEEDS for k in keys))
        sel=select(parent,keys)
        print('selected',group,sel['winner'])
        tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(sel,indent=2))
        tmp.replace(target)
    wait_until(target.exists)
    winner=json.loads(target.read_text())['winner']
    if winner!=parent:config[group]=winner
    return winner

if __name__=='__main__':
    R.mkdir(exist_ok=True)
    setup()
    idx=int(sys.argv[1])
    parent=BASE
    cfg=dict(time='off',loss='ce')
    for group in GROUPS:
        parent=stage(group,idx,parent,cfg)
