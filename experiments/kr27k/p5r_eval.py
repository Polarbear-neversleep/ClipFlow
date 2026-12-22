"""Lock a recipe per family by mean April validation NDCG, before scoring May."""
import sys,json,hashlib
import numpy as np
import torch
from clipflow.ranking.fine.hybrid import R,P,p,make,dataset,SEEDS,GRID,FAMILIES,EXTRA
from experiments.kr27k.p5r_extra import attach
from experiments.kr27k.p5_eval import stats,attribution
from clipflow.data.slates import HOLD
from clipflow.ranking.fine.baseline import DISCOUNT,N

def original(k,a):
    return k in ('din','long') and a=='base'

def path(k,a,s):
    return P/f'{k}_{s}' if original(k,a) else R/f'{k}_{a}_{s}'

def lock(arms):
    result={}
    for k,a in arms:
        rows=[]
        for s in SEEDS:
            f=path(k,a,s)
            row=json.loads(f.with_suffix('.json').read_text())
            assert row['sha256']==hashlib.sha256(f.with_suffix('.pt').read_bytes()).hexdigest()
            assert row['best']==max(x[2] for x in row['curve'])==row['curve'][row['step']-1][2]
            rows.append(row)
        result[k+'_'+a]=dict(val=np.mean([x['best'] for x in rows]),steps=[r['step'] for r in rows],
                             sha=[x['sha256'] for x in rows])
    picks={k:max(GRID,key=lambda a:result[k+'_'+a]['val']) for k in FAMILIES if all((k,a) in arms for a in GRID)}
    return dict(arms=result,picks=picks)

def measure(z,a,route):
    y=a['y']
    assert z.shape==y.shape and np.isfinite(z).all()
    idx=np.argsort(-z,kind='stable')
    top=np.take_along_axis(y,idx[:,:10],1)
    terms=top*DISCOUNT/DISCOUNT.cumsum()[a['size'].clip(max=10)-1,None]
    m=p.metrics(y,a['size'],idx)
    return m,dict(metrics=m.mean(0).tolist(),top1=float(top[:,0].mean()),
                  bands=[float(x.sum(1).mean()) for x in (terms[:,:1],terms[:,1:3],terms[:,3:])],
                  sources=stats(y,route,idx))

def predict(k,a,s,d,raw):
    if original(k,a):
        return np.load(P/f'scores_{k}_{d}_{s}.npy')
    model=make(k,a)
    ck,mu,sd=torch.load(path(k,a,s).with_suffix('.pt'),weights_only=True,map_location='cpu')
    model.load_state_dict(ck)
    z=p.predict(model,dataset(raw,mu.numpy(),sd.numpy(),k,a))
    if z.ndim==3:z=z[:,:,0]
    np.save(R/f'scores_{k}_{a}_{d}_{s}.npy',z)
    return z

def protect(din,long):
    # Force exactly one DIN leader and keep LONGER's relative order elsewhere.
    scores=long.copy()
    scores[np.arange(len(din)),din.argmax(1)]=long.max(1)+1
    return scores

def intervals(panel,active,refs):
    # Reuse identical cluster weights for all paired comparisons.
    rng=np.random.default_rng(20261217)
    names=list(panel)
    data=np.stack(list(panel.values()),axis=2).reshape(len(active),-1)
    out=[]
    for _ in range(20):
        w=rng.poisson(1.,size=(100,len(active)))
        out.append(((w@data).reshape(100,8,len(names),2)/(w@active)[:,:,None,None]).mean(1))
    samples=np.vstack(out)
    return {ref:{name:np.quantile(samples[:,i]-samples[:,names.index(ref)],[.025,.975],axis=0).T.tolist()
            for i,name in enumerate(names) if name!=ref} for ref in sorted(refs)}

def main(section):
    arms=[(k,a) for k in FAMILIES for a in GRID] if section in ('common','extended') else [
        ('din','base'),('long','base'),('hy','base'),*[('din' if a in ['click','like','dual'] else 'hy',a) for a in EXTRA]]
    config=lock(arms)
    print(config['picks'])
    (R/f'{section}_lock.json').write_text(json.dumps(config,indent=2))
    names=list(config['arms'])+['protect']
    active=np.zeros((N,8))
    panel={key:np.zeros((N,8,2)) for key in names}
    raw={}
    for j,(s,d) in enumerate((s,d) for s in SEEDS for d in HOLD):
        pack=p.load(d,s)
        if section=='behavior':attach(pack,[d],s,False)
        route=attribution(pack,d)
        u=pack['u']
        active[u,j]=1
        row=raw[f'{d}_{s}']={}
        preds={}
        for k,a in arms:
            if section=='extended' and a!='full' and not original(k,a):
                prior=json.loads((R/'common_lock.json').read_text())
                assert prior['arms'][k+'_'+a]==config['arms'][k+'_'+a]
                z=np.load(R/f'scores_{k}_{a}_{d}_{s}.npy')
            else:
                z=predict(k,a,s,d,pack)
            preds[k+'_'+a]=z
        preds['protect']=protect(preds['din_base'],preds['long_base'])
        for name,z in preds.items():
            m,row[name]=measure(z,pack,route)
            panel[name][u,j]=m[:,1:]
        print(d,s,[round(row[key]['metrics'][2],5) for key in names])
    avg={}
    for name in names:
        rows=[r[name] for r in raw.values()]
        avg[name]={key:np.mean([r[key] for r in rows],0).tolist() for key in ('metrics','top1','bands')}
        avg[name]['sources']={k:(np.sum([r['sources'][k] for r in rows],0)/2).tolist() for k in rows[0]['sources']}
    refs={'din_base','long_base','din_'+config['picks'].get('din','base'),'long_'+config['picks'].get('long','base')}
    if section=='behavior':refs.update(['hy_base','hy_plain'])
    ci=intervals(panel,active,refs)
    (R/f'{section}.json').write_text(json.dumps(dict(avg=avg,daily=raw,ci=ci),indent=2,allow_nan=False))
    print('complete',section)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.12)
    main(sys.argv[1])
