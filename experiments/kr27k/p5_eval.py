"""Forward replay. Require ALL selected model digests before scoring the holdout."""
import json,hashlib
import numpy as np
import torch
from clipflow.data.slates import ROOT,P,SEEDS,HOLD,M,contains
from clipflow.ranking.fine.baseline import load,net,batches,predict,tree_features,metrics,N,KINDS

SOURCES=['tag','author_new','tower_new','cf_only','tr_only','both']
def attribution(a,d):
    with np.load(ROOT/f'rule_{d}.npz') as r:
        np.testing.assert_array_equal(r['users'],a['u'])
        base=a['u'].astype(np.int64)[:,None]*M
        tag=contains(base+a['pool'],base+r['tag'])
    route=a['route']
    # Relative to the rule pool. Author supplement may also appear in the tower head.
    return np.where((route==0)|(route==2),np.where(tag,0,1),np.where(route==1,2,route))

def stats(y,route,order):
    before=y.copy()
    before[:,10:]=False
    after=np.zeros_like(y)
    np.put_along_axis(after,order[:,:10],True,1)
    after &= y
    def counts(mask):
        return np.bincount(route[mask],minlength=len(SOURCES))
    values=np.array([counts(z) for z in [y,before,after,after&~before,before&~after]])
    assert (values[1]+values[3]-values[4]==values[2]).all()
    return dict(zip(SOURCES,values.T.tolist()))

def boot(diff,users):
    # Cluster all dates and both seeds by user. Resample and renormalize each day.
    rng=np.random.default_rng(20261217)
    out=[]
    for j in range(20):
        w=rng.poisson(1.,size=(100,len(users)))
        out.append(((w@diff.reshape(len(users),-1)).reshape(100,-1,2)/
                    (w@users)[:,:,None]).mean(1))
    return np.quantile(np.vstack(out),[.025,.975],axis=0).T.tolist()

def main():
    import lightgbm as lgb
    locked={}
    for k in KINDS:
        for s in SEEDS:
            tag=f'{k}_{s}'
            info=json.loads((P/f'{tag}.json').read_text())
            file=P/(tag+('.txt' if k=='tree' else '.pt'))
            assert hashlib.sha256(file.read_bytes()).hexdigest()==info['sha256']
            locked[tag]=info['sha256']
    (P/'rank_lock.json').write_text(json.dumps(locked,indent=2))
    arms=['recall',*KINDS,'oracle']
    panel=np.zeros((len(arms),N,len(SEEDS)*len(HOLD),3))
    active=np.zeros(panel.shape[1:3])
    raw={}
    for j,s in enumerate(SEEDS):
        models={}
        for k in KINDS:
            if k=='tree':
                models[k]=lgb.Booster(model_file=str(P/f'tree_{s}.txt'))
            else:
                ck,mu,sd=torch.load(P/f'{k}_{s}.pt',weights_only=True,map_location='cpu')
                model=net(k)
                model.load_state_dict(ck)
                models[k]=(model,mu.numpy(),sd.numpy())
        for l,d in enumerate(HOLD):
            a=load(d,s)
            route=attribution(a,d)
            u,y,size=a['u'],a['y'],a['size']
            idx=j*len(HOLD)+l
            active[u,idx]=1
            result=raw[f'{d}_{s}']={}
            for i,k in enumerate(arms):
                if k=='recall':
                    z=-np.broadcast_to(np.arange(100),y.shape)
                elif k=='oracle':
                    z=y.astype(float)
                elif k=='tree':
                    z=models[k].predict(tree_features(a),num_threads=6).reshape(-1,100)
                else:
                    model,mu,sd=models[k]
                    z=predict(model,batches(a,mu,sd))
                assert z.shape==y.shape and np.isfinite(z).all()
                order=np.argsort(-z,axis=1,kind='stable')
                np.testing.assert_array_equal(np.take_along_axis(y,order,1).sum(1),y.sum(1))
                m=metrics(y,size,order)
                panel[i,u,idx]=m
                result[k]=dict(metrics=m.mean(0).tolist(),sources=stats(y,route,order))
                if k in KINDS:
                    np.save(P/f'scores_{k}_{d}_{s}.npy',z.astype('f'))
            print(d,s,[round(result[k]['metrics'][2],6) for k in arms])
    mean=(panel.sum(1)/active.sum(0)[None,:,None]).mean(1)
    assert np.ptp(mean[:,0])==0
    ci={}
    for i,j in [(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)]:
        ci[arms[i]+'-'+arms[j]]=boot((panel[i]-panel[j])[:,:,1:],active)
    report=dict(mean=dict(zip(arms,mean.tolist())),ci=ci,counts=['pool','before','after','in','out'],daily=raw)
    (P/'hold.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['mean'],ci)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.14)
    main()
