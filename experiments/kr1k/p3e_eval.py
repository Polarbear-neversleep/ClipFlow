"""Paired comparisons, keeping temporal selection separate from diagnostic arms."""
import json
import numpy as np
from experiments.kr1k.p3e import config, OUT, ROOT, PLANS, SEEDS, WINDOWS, metrics, stats


def evaluate(w,*,files=None,out=OUT,plans=PLANS):
    names=list(files) if files else [k+'_'+v for k in ('din','long') for v in ('selected','h50','h100','h200','transfer')]+['long_merge']
    days=[20220422,20220423] if w=='early' else WINDOWS[w]
    daily={}
    blocks=[]
    checks={}
    migration={}
    for s in SEEDS:
        preds={}
        for name in names:
            folder,stem=files[name] if files else (out,name)
            with np.load(folder/f'{w}_{s}_{stem}.npz') as f:
                preds[name]=dict(f)
            if w!='early' and name.endswith('_h50'):
                base='wide' if name.startswith('din') else 'long'
                with np.load(ROOT/'d'/f'{w}_{s}_14_{base}_cap.npz') as ref:
                    np.testing.assert_array_equal(preds[name]['users'],ref['users'])
                    delta=np.abs(preds[name]['scores']-ref['scores'])
                    checks[f'{s}_{name}']=float(delta.max())
                    np.testing.assert_allclose(preds[name]['scores'],ref['scores'],atol=1e-4,rtol=1e-4)
        off=0
        for j,d in enumerate(days):
            with np.load(ROOT/f'day_{d}_{s}.npz') as f:
                u,y,new,size=f['users'],f['y'][:,:,0],f['new'],f['size']
            ix=slice(off,off+len(u))
            per={}
            baseline={}
            for name,p in preds.items():
                np.testing.assert_array_equal(u,p['users'][ix])
                order=np.argsort(-p['scores'][ix],axis=1,kind='stable')
                per[name]=metrics(order,y,new,size)
                if files:
                    hits=(np.argsort(order,axis=1)<10)&(y>0)
                    family=name.split('_')[0]
                    if name==family+'_selected':
                        baseline[family]=hits
                    gain=hits&~baseline[family]
                    lost=baseline[family]&~hits
                    migration[name]=migration.get(name,0)+np.array([gain.sum(),lost.sum(),
                        (gain&new).sum(),(lost&new).sum()])/len(SEEDS)
            daily.setdefault(d,{})[s]={k:stats(v) for k,v in per.items()}
            x=np.stack(list(per.values()),axis=1)/len(SEEDS)
            if s==SEEDS[0]:
                blocks.append([u,x])
            else:
                np.testing.assert_array_equal(u,blocks[j][0])
                blocks[j][1]+=x
            off+=len(u)
        assert all(len(p['users'])==off for p in preds.values())
    users=np.unique(np.concatenate([u for u,_ in blocks]))
    weights=np.random.default_rng(2026).multinomial(len(users),np.ones(len(users))/len(users),size=2000)
    boot=0
    avg=0
    for u,x in blocks:
        wts=weights[:,np.searchsorted(users,u)]
        boot+=(wts/wts.sum(1,keepdims=True))@x[:,:,:3].reshape(len(u),-1)/len(days)
        avg+=np.stack([stats(x[:,i]) for i in range(len(names))])
    avg[:,:3]/=len(days)
    boot=boot.reshape(2000,len(names),3)
    ci={}
    for i,name in enumerate(names):
        ci[name]={b:np.quantile(boot[:,i]-boot[:,j],[.025,.975],axis=0).T.tolist()
                  for j,b in enumerate(names) if i!=j}
        print(w,name,*np.round(avg[i,[0,1,2,4]],7))
    return dict(mean=dict(zip(names,avg.tolist())),daily=daily,ci=ci,checks=checks,
                migration={k:v.tolist() for k,v in migration.items()},
                selection={k:config(w,k,out,plans) for k in ('din','long')},
                runs={p.stem:json.loads(p.read_text()) for p in out.glob(w+'_*.json')})


if __name__=='__main__':
    result={w:evaluate(w) for w in ('april','may','early')}
    result['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    (ROOT.parent/'p3e_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
