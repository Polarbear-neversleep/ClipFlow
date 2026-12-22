"""Compare every predeclared window endpoint. Resample users across days."""
import json
import sys
import numpy as np
from experiments.kr1k.p3d import DEST, SEEDS, WINDOWS, ROOT, metrics, stats


def evaluate(w,kinds):
    daily={}
    runs={}
    blocks=[]
    migration={}
    for seed in SEEDS:
        preds={}
        for n in (4,7,14):
            for k in kinds:
                if k in ('uniform','hard') and n!=14:
                    continue
                name=f'{w}_{seed}_{n}_{k}'
                report=json.loads((DEST/(name+'.json')).read_text())
                runs[name]=report
                for stop in report['scores']:
                    with np.load(DEST/f'{name}_{stop}.npz') as f:
                        preds[f'{k}_{n}_{stop}']=dict(f)
        off=0
        for j,d in enumerate(WINDOWS[w]):
            with np.load(ROOT/f'day_{d}_{seed}.npz') as f:
                u,y,new,size=f['users'],f['y'][:,:,0],f['new'],f['size']
            ix=slice(off,off+len(u))
            rank={}
            for name,arr in preds.items():
                np.testing.assert_array_equal(u,arr['users'][ix])
                rank[name]=np.argsort(np.argsort(-arr['scores'][ix],axis=1,kind='stable'),axis=1)
            if 'long' in kinds:
                for name in list(rank):
                    if name.startswith('long_'):
                        for base,label in [('din_4_full','oldmix'),(name.replace('long','din'),'mix')]:
                            if label=='mix' and name=='long_4_full':
                                continue
                            z=.75/(10+rank[base])+.25/(10+rank[name])
                            rank[name.replace('long',label)]=np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1)
                if 'wide' in kinds:
                    z=.75/(10+rank['din_14_full'])+.25/(10+rank['wide_14_full'])
                    rank['dinmix_14_full']=np.argsort(np.argsort(-z,axis=1,kind='stable'),axis=1)
            per={}
            for key,r in rank.items():
                per[key]=metrics(np.argsort(r,axis=1),y,new,size)
                k,n,stop=key.split('_')
                if key in preds:
                    np.testing.assert_allclose(stats(per[key]),runs[f'{w}_{seed}_{n}_{k}']['scores'][stop][str(d)])
                gain=(r<10)&(rank['din_4_full']>=10)&(y>0)
                lost=(r>=10)&(rank['din_4_full']<10)&(y>0)
                migration[key]=migration.get(key,0)+np.array([gain.sum(),lost.sum(),(new&gain).sum(),(new&lost).sum()])/len(SEEDS)
            daily.setdefault(d,{})[seed]={k:stats(v) for k,v in per.items()}
            x=np.stack(list(per.values()),axis=1)
            if seed==SEEDS[0]:
                keys=list(per)
                blocks.append([u,x/len(SEEDS)])
            else:
                assert list(per)==keys
                np.testing.assert_array_equal(u,blocks[j][0])
                blocks[j][1]+=x/len(SEEDS)
            off+=len(u)
        assert all(len(v['users'])==off for v in preds.values())
    users=np.unique(np.concatenate([u for u,_ in blocks]))
    weights=np.random.default_rng(2026).multinomial(len(users),np.ones(len(users))/len(users),size=2000)
    avg=0
    boot=0
    for u,x in blocks:
        a=weights[:,np.searchsorted(users,u)]
        boot+=(a/a.sum(1,keepdims=True))@x[:,:,:3].reshape(len(u),-1)/len(blocks)
        avg+=np.stack([stats(x[:,i]) for i in range(len(keys))])
    avg[:,:3]/=len(blocks)
    boot=boot.reshape(2000,len(keys),3)
    ci={}
    for i,name in enumerate(keys):
        k,n,end=name.split('_')
        bases=['din_4_full',k+'_4_full','din_14_full','long_14_cap','long_14_full','uniform_14_cap','wide_14_cap']
        bases+=[f'{a}_{n}_{end}' for a in ('wide','narrow','fixed','blind','din')]
        bases+=['dinmix_14_full','wide_14_full']
        ci[name]={b:np.quantile(boot[:,i]-boot[:,keys.index(b)],[.025,.975],axis=0).T.tolist()
                  for b in bases if b in keys and b!=name}
        print(w,name,*np.round(avg[i,[0,1,2,4]],7))
    return dict(mean=dict(zip(keys,avg.tolist())),daily=daily,ci=ci,runs=runs,
                migration={k:v.tolist() for k,v in migration.items()})


if __name__=='__main__':
    kinds=sys.argv[1:] or ['din','long','narrow','wide','gate','fixed','blind','uniform','hard']
    data={w:evaluate(w,kinds) for w in WINDOWS}
    data['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    data['migration_fields']=['gained_vs_gpu_din4','lost_vs_gpu_din4','new_gained','new_lost']
    data['training_fields']=['day','lists','positive_lists','positive_items']
    suffix='partial' if sys.argv[1:] else 'results'
    (ROOT.parent/f'p3d_{suffix}.json').write_text(json.dumps(data,indent=2,allow_nan=False))
