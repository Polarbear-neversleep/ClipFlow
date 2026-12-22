"""Train on complete hit lists; choose one of three checkpoints on Apr 30 only."""
import sys,json,hashlib,time
import numpy as np
import torch
from torch import nn
from clipflow.ranking.fine.rankers import Rank
from clipflow.data.slates import P,TRAIN,VAL,HOLD,FIELDS,LOCK,SEEDS
from clipflow.data.partition import N

BS=128
STEPS=[30,60,90]
DEPTH=50
KINDS=['tree','din','long']
DISCOUNT=1/np.log2(np.arange(2,12))

def metrics(y,size,order):
    top=np.take_along_axis(y,order[:,:10],1)
    ideal=DISCOUNT.cumsum()[size.clip(max=10)-1]
    return np.column_stack([y.sum(1)/size,top.sum(1)/size,(top*DISCOUNT).sum(1)/ideal])

def load(day,seed):
    audit=json.loads((P/'audit.json').read_text())
    assert audit['lock']==LOCK and audit['fields']==FIELDS
    path=P/f'{day}_{seed}.npz'
    row=audit['days'][path.stem]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    with np.load(path) as f:
        data=dict(f)
    order=np.broadcast_to(np.arange(100),data['y'].shape)
    np.testing.assert_allclose(metrics(data['y'],data['size'],order).mean(0),row['reference'],atol=1e-12)
    return data

def training(seed):
    parts=[]
    for d in TRAIN:
        a=load(d,seed)
        keep=a['y'].any(1)
        parts.append({k:a[k][keep] for k in ['x','u','i','h','age','y']})
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

def tree_features(a):
    return np.concatenate([a['x'],a['i']],2).reshape(-1,len(FIELDS)+2)

def net(kind):
    model=Rank(kind,64,4,2)
    model.person=nn.Embedding(N,64)
    model.context=nn.Linear(len(FIELDS),64)
    return model.cuda()

def batches(a,mu,sd):
    x=a['x']
    return [torch.from_numpy(np.ascontiguousarray(z)) for z in
            [a['u'],a['i'].astype(np.int32),a['h'][:,:DEPTH].astype(np.int32),
             ((x-mu)/sd).clip(-8,8),a['age'][:,:DEPTH],a['y'].astype(np.float32)]]

@torch.no_grad()
def predict(model,data):
    model.eval()
    return torch.cat([model(*(v[j:j+BS].cuda() for v in data[:-1]))
                      for j in range(0,len(data[0]),BS)]).cpu().numpy()

def train(kind,seed):
    start=time.monotonic()
    path=P/f'{kind}_{seed}'
    tr=training(seed)
    va=load(VAL[0],seed)
    n=len(tr['u'])
    log=dict(kind=kind,seed=seed,lists=n,hits=int(tr['y'].sum()),curve=[],train=TRAIN,val=VAL)
    print('loaded',log)
    def check(z,step):
        assert np.isfinite(z).all()
        scores=metrics(va['y'],va['size'],np.argsort(-z,kind='stable')).mean(0).tolist()
        log['curve'].append(scores)
        print(kind,seed,step,scores,round(time.monotonic()-start))
        if 'best' not in log or scores[2]>log['best']:
            log.update(best=scores[2],step=step)
            return True
        return False
    if kind=='tree':
        import lightgbm as lgb
        data=lgb.Dataset(tree_features(tr),label=tr['y'].ravel().astype(np.int32),
                         group=np.full(n,100),categorical_feature=[len(FIELDS),len(FIELDS)+1])
        params=dict(objective='lambdarank',label_gain=[0,1],lambdarank_truncation_level=13,
                    num_leaves=31,min_data_in_leaf=250,learning_rate=.06,max_bin=127,verbosity=-1,
                    num_threads=8,seed=seed,deterministic=True,force_col_wise=True)
        log.update(params=params)
        model=lgb.train(params,data,num_boost_round=max(STEPS))
        val=tree_features(va)
        for step in STEPS:
            if check(model.predict(val,num_iteration=step,num_threads=8).reshape(-1,100),step):
                model.save_model(str(path)+'.txt',num_iteration=step)
    else:
        torch.manual_seed(seed)
        gen=torch.Generator().manual_seed(seed)
        model=net(kind)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=True)
        mu=tr['x'].mean((0,1),dtype=np.float64).astype('f')
        sd=tr['x'].std((0,1),dtype=np.float64).clip(.001).astype('f')
        train_data=batches(tr,mu,sd)
        val=batches(va,mu,sd)
        log.update(params=sum(p.numel() for p in model.parameters()),batch=BS,history=DEPTH,lr=.001,loss=[])
        for ep in range(1,4):
            model.train()
            losses=[]
            for j,idx in enumerate(torch.randperm(n,generator=gen).split(BS)):
                *inputs,y=[v[idx].cuda() for v in train_data]
                z=model(*inputs)
                loss=(-(z.log_softmax(1)*y).sum(1)/y.sum(1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
                losses.append(loss.detach())
                if j%400==0:
                    print(kind,seed,ep,j,loss.item(),round(time.monotonic()-start))
            log['loss'].append(torch.stack(losses).mean().item())
            if check(predict(model,val),ep):
                torch.save((model.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),str(path)+'.pt')
        log['peak_MiB']=torch.cuda.max_memory_allocated()/2**20
    log['seconds']=time.monotonic()-start
    model_file=path.with_suffix('.txt' if kind=='tree' else '.pt')
    log['sha256']=hashlib.sha256(model_file.read_bytes()).hexdigest()
    path.with_suffix('.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print('selected',kind,seed,log['step'],log['seconds'])

if __name__=='__main__':
    kind=sys.argv[1]
    assert kind in KINDS
    if kind!='tree':
        torch.cuda.set_per_process_memory_fraction(.16)
    for seed in SEEDS:
        if not (P/f'{kind}_{seed}.json').exists():
            train(kind,seed)
