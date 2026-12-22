"""CPU comparison. Same feature columns, complete positive-bearing slates, 3 checkpoints."""
import sys,time,json,gc
import torch
import numpy as np
import lightgbm as lgb
from torch import nn
from clipflow.ranking.coarse.candidates import R,TR,VA,HOLD,SEEDS,D,K,digest

def read(d,s,training=False):
    assert d in D and s in SEEDS
    path=R/f'{d}_{s}.npz'
    for _ in range(360):
        if path.exists():break
        time.sleep(5)
    with np.load(path) as f:
        y=f['y']
        m=y.any(1) if training else slice(None)
        x=f['x'][m]
        # Membership is explicit; do not make outsiders indistinguishable from rank 90.
        x[:,100:,0]=101
        x[:,100:,1]=0
        x=np.concatenate([x,f['r'][m]],2)
        return x,y[m],f['pool'][m]>=0,f['size'][m]

def trainset(s,days=TR):
    data=[read(d,s,True) for d in days]
    return [np.concatenate(col) for col in zip(*data)]

class DCN(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.cross=nn.ModuleList([nn.Linear(width,width) for _ in range(2)])
        self.deep=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.head=nn.Linear(width+32,1)
    def forward(self,x):
        h=x
        for layer in self.cross:h=h+x*layer(h)
        return self.head(torch.cat([h,self.deep(x)],-1)).squeeze(-1)

def train(kind,s,days=TR,folder=R):
    x,y,ok,_=trainset(s,days)
    stem=folder/f'{kind}_{s}'
    print(stem,x.shape,ok.sum(),y.sum(),time.ctime())
    if kind=='tree':
        data=lgb.Dataset(x[ok],label=y[ok].astype(np.float32),group=ok.sum(1))
        del x,y,ok
        cfg=dict(objective='lambdarank',label_gain=[0,1],lambdarank_truncation_level=103,
                 num_leaves=31,min_data_in_leaf=250,num_threads=8,max_bin=127,learning_rate=.06,
                 deterministic=True,force_col_wise=True,seed=s)
        model=lgb.train(cfg,data,num_boost_round=90)
        for j in range(1,4):model.save_model(str(stem)+f'_{j}.model',num_iteration=j*30)
        return
    assert kind=='dcn'
    torch.manual_seed(s)
    flat=x[ok]
    mu=flat.mean(0,dtype=np.float64).astype('f')
    sd=flat.std(0,dtype=np.float64).clip(.001).astype('f')
    del flat
    x-=mu
    x/=sd
    np.clip(x,-6,6,out=x)
    x,y,ok=map(torch.from_numpy,[x,y,ok])
    model=DCN(x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for j in range(1,4):
        for idx in torch.randperm(len(x)).split(128):
            z=model(x[idx]).masked_fill(~ok[idx],-1e6)
            loss=(-(z.log_softmax(1)*y[idx]).sum(1)/y[idx].sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        print(stem,j,float(loss.detach()),time.ctime())
        torch.save((model.state_dict(),torch.from_numpy(mu),torch.from_numpy(sd)),str(stem)+f'_{j}.model')

@torch.inference_mode()
def predict(kind,s,days,steps,folder=R,save=None):
    rows=[]
    for d in days:
        x,y,ok,size=read(d,s)
        scores=[]
        z=np.full(y.shape,-np.inf,np.float32)
        for j in steps:
            path=folder/f'{kind}_{s}_{j}.model'
            if kind=='tree':
                model=lgb.Booster(model_file=str(path))
                if j==1:z[ok]=0
                z[ok]=(z[ok] if len(steps)>1 else 0)+model.predict(
                    x[ok],start_iteration=(j-1)*30 if len(steps)>1 else 0,num_threads=8)
            else:
                state,mu,sd=torch.load(path,map_location='cpu',weights_only=True)
                net=DCN(x.shape[-1])
                net.load_state_dict(state)
                z[ok]=torch.cat([net(((batch-mu)/sd).clamp(-6,6)) for batch in torch.from_numpy(x[ok]).split(65536)]).numpy()
            assert np.isfinite(z[ok]).all()
            idx=np.argpartition(-z,99,axis=1)[:,:100]
            # Stable tie break by original pool order.
            cut=np.take_along_axis(z,idx,1).min(1,keepdims=True)
            selected=z>cut
            ties=z==cut
            selected|=ties&(ties.cumsum(1)<=100-selected.sum(1,keepdims=True))
            assert (selected.sum(1)==100).all()
            scores.append(float(((selected&y).sum(1)/size).mean()))
        print(kind,s,d,scores,time.ctime())
        rows.append(scores)
        if save is not None:save(d,z)
        elif d in HOLD:np.save(R/f'{kind}_{s}_{d}.npy',z)
    return rows

if __name__=='__main__':
    kind=sys.argv[1]
    if len(sys.argv)>2:
        s=int(sys.argv[2])
        assert s in SEEDS
        train(kind,s)
        gc.collect()
        vals=predict(kind,s,VA,[1,2,3])
        (R/f'{kind}_{s}.json').write_text(json.dumps(vals))
    else:
        curves=[json.loads((R/f'{kind}_{s}.json').read_text()) for s in SEEDS]
        j=int(np.argmax(np.mean(curves,axis=(0,1))))+1
        lock=dict(curves=curves,step=j,hashes=[digest(R/f'{kind}_{s}_{j}.model') for s in SEEDS])
        path=R/f'{kind}_lock.json'
        if path.exists():assert json.loads(path.read_text())==lock
        else:path.write_text(json.dumps(lock,indent=2))
        for s in SEEDS:predict(kind,s,HOLD,[j])
