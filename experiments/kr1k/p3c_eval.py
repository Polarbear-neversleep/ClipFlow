"""Report all trials. Bootstrap whole users jointly across days, seeds averaged."""
import json
import sys
import numpy as np
from experiments.kr1k.p3c import GRID, C, KINDS, ROOT, WINDOWS, SEEDS, TRAIN
from experiments.kr1k.p3_eval import metrics, stats
from experiments.kr1k.p3b import OUT

def evaluate(w,stages):
    models=['din50','click','both']+[f'{stage}_{k}' for stage in stages for k in KINDS]
    if 'refit' in stages:
        models+=['abs_hstu','rel_hstu']
    keys=models+['mix_'+k for k in models if k.startswith(('fixed_','refit_'))]
    migration={}
    daily={}
    records={}
    training={}
    blocks=[]
    for s in SEEDS:
        for d in TRAIN[w]:
            with np.load(ROOT/f'day_{d}_{s}.npz') as f:
                y=f['y'][:,:,0]
                training.setdefault(s,{})[d]=[len(y),int((y.sum(1)>0).sum()),int(y.sum())]
        scores={}
        for name in models:
            if '_' in name:
                stage,k=name.split('_')
                prefix=C/f'{stage}_{w}_{s}_{k}_0'
                records[prefix.name]=json.loads(prefix.with_suffix('.json').read_text())
            else:
                prefix=OUT/f'{w}_{s}_{name}'
            with np.load(prefix.with_suffix('.npz')) as f:
                scores[name]=dict(f)
        offset=0
        for j,d in enumerate(WINDOWS[w]):
            with np.load(ROOT/f'day_{d}_{s}.npz') as f:
                u,y,new,size=f['users'],f['y'][:,:,0],f['new'],f['size']
            pick=slice(offset,offset+len(u))
            per={}
            ranks={}
            for k,f in scores.items():
                np.testing.assert_array_equal(f['users'][pick],u)
                order=np.argsort(-f['scores'][pick],axis=1,kind='stable')
                ranks[k]=np.argsort(order,axis=1)
            for k in keys:
                if k.startswith('mix_'):
                    # One pre-specified weight for all expanded models, including DIN.
                    blend=.75/(10+ranks['din50'])+.25/(10+ranks[k[4:]])
                    ranks[k]=np.argsort(np.argsort(-blend,axis=1,kind='stable'),axis=1)
                order=np.argsort(ranks[k],axis=1)
                per[k]=metrics(order,y,new,size)
                gain=(ranks[k]<10)&(ranks['din50']>=10)&(y>0)
                loss=(ranks[k]>=10)&(ranks['din50']<10)&(y>0)
                delta=np.array([gain.sum(),loss.sum(),(gain&new).sum(),(loss&new).sum()])
                migration[k]=migration.get(k,0)+delta/len(SEEDS)
                if '_' in k and not k.startswith('mix_'):
                    stage,kind=k.split('_')
                    prev=records[f'{stage}_{w}_{s}_{kind}_0']['curve'][-1]['daily'][str(d)]
                    np.testing.assert_allclose(stats(per[k]),prev)
            daily.setdefault(d,{})[s]={k:stats(v) for k,v in per.items()}
            x=np.stack(list(per.values()),axis=1)
            if s==SEEDS[0]:
                blocks.append([u,x/len(SEEDS)])
            else:
                np.testing.assert_array_equal(u,blocks[j][0])
                blocks[j][1]+=x/len(SEEDS)
            offset+=len(u)
        assert all(len(f['users'])==offset for f in scores.values())
    universe=np.unique(np.concatenate([a for a,b in blocks]))
    wt=np.random.default_rng(2026).multinomial(len(universe),np.ones(len(universe))/len(universe),size=2000)
    avg=0
    bootstrap=0
    for u,x in blocks:
        wt_day=wt[:,np.searchsorted(universe,u)]
        bootstrap+=(wt_day/wt_day.sum(1,keepdims=True))@x[:,:,:3].reshape(len(u),-1)/len(blocks)
        avg+=np.stack([stats(x[:,i]) for i in range(len(keys))])
    avg[:,:3]/=len(blocks)
    bootstrap=bootstrap.reshape(2000,len(keys),3)
    ci={}
    for j,k in enumerate(keys):
        bases=['din50']
        if k in ('abs_hstu','rel_hstu'):
            bases+=['fixed_hstu','noage_hstu']
        elif '_' in k:
            bases.append(k.rsplit('_',1)[0]+'_din')
        ci[k]={base:np.quantile(bootstrap[:,j]-bootstrap[:,keys.index(base)],[.025,.975],axis=0).T.tolist()
               for base in bases if base!=k}
        print(w,k,*np.round(avg[j,[0,1,2,4]],7))
    if 'refit' in stages:
        for path in C.glob(f'probe_{w}_*.json'):
            records[path.stem]=json.loads(path.read_text())
        for k in KINDS:
            for j in range(len(GRID)):
                path=C/f'tune_{w}_42_{k}_{j}.json'
                records[path.stem]=json.loads(path.read_text())
    return dict(mean=dict(zip(keys,avg.tolist())),daily=daily,ci=ci,trials=records,training=training,
                migration={k:v.tolist() for k,v in migration.items()})


if __name__=='__main__':
    stages=sys.argv[1:] or ['fixed','noage','small','timed','refit']
    data={w:evaluate(w,stages) for w in WINDOWS}
    data['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    data['migration_fields']=['gained_vs_din50','lost_vs_din50','new_gained','new_lost']
    data['training_fields']=['lists','lists_with_positive','positive_items']
    data['batch']={s:32 if s in ('small','timed') else 128 for s in stages+['tune','probe','abs','rel']}
    data['config']=['width','heads (DIN unused)','layers (DIN unused)','length','lr','use_age','merge (LONGER only)']
    name='partial' if sys.argv[1:] else 'results'
    (ROOT.parent/f'p3c_{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False))
