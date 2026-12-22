"""Compare matched two-tower predictions against both direct and fused P4b controls."""
import json,sys
import numpy as np
from clipflow.retrieval.compare import score,FIELDS
from experiments.kr27k.p4_negative import DEST
from clipflow.retrieval.sparse import OUT,ROOT,positive,M,N
from clipflow.retrieval.popular import WINDOWS
from clipflow.retrieval.two_tower import SEEDS

MODES=['base','random','hard','attention','random_attention','hard_attention']
PAIRS=[('hard','random'),('hard_attention','random_attention'),
       ('hard_attention','hard'),('random_attention','random'),('hard_attention','attention')]


def metrics(z,ref):
    a=z.sum(0)
    a[[0,1,2,9]]/=len(z)
    a=np.r_[a,ref[:,3].sum()-a[3]+a[4],ref[:,5].sum()-a[5]+a[6]]
    return dict(zip(FIELDS,a.tolist()))


def day(d,modes):
    u,v,_=positive(d)
    keys=np.unique(u.astype(np.int64)*M+v)
    users,size=np.unique(keys//M,return_counts=True)
    truth=keys%M
    off=np.r_[0,size.cumsum()]
    with np.load(ROOT/f'rule_{d}.npz') as f:
        np.testing.assert_array_equal(users,f['users'])
        rule=f['pool']
    results={}
    per_seed={}
    for seed in SEEDS:
        data={}
        stats={}
        for mode in modes:
            with np.load((OUT if mode=='base' else DEST)/f'tower{d}_{seed}_{mode}.npz') as f:
                np.testing.assert_array_equal(users,f['users'])
                if mode=='base':
                    catalog=int(f['catalog'])
                assert int(f['catalog'])==catalog
                raw=f['top']
                hot=score([rule,f['hot']],off,truth,3,emit=True)[1]
                stats[mode]=dict(loss=f['loss'].tolist(),catalog=catalog,
                                 diag=f['diag'].tolist() if 'diag' in f else [])
                for kind,pool in [('direct',raw),('hot',hot)]:
                    if mode=='base':
                        data[kind]=pool
                    assert (np.diff(np.sort(pool,axis=1),axis=1)>0).all()
                    z=score([data[kind],pool],off,truth)
                    assert (z[:,9]==100).all()
                    key=kind+'_'+mode
                    stats[mode][kind]=metrics(z,data[kind+'_ref'] if mode!='base' else z)
                    if mode=='base':
                        data[kind+'_ref']=z
                    results[key]=results.get(key,0)+z/len(SEEDS)
        per_seed[seed]=stats
    summary={k:metrics(z,results[k.split('_')[0]+'_base']) for k,z in results.items()}
    return users,results,summary,per_seed


def run(modes,windows):
    days,meta,mean,ci={},{},{},{}
    old=json.loads((ROOT/'multi_tower.json').read_text())
    for window in windows:
        ds=WINDOWS[window]
        boot=0
        draws=np.random.default_rng(2026).multinomial(N,np.full(N,1/N),size=1500).astype(np.float32)
        for d in ds:
            users,out,days[d],meta[d]=day(d,modes)
            for k,b in [('hot_base','base_hot'),('direct_base','base')]:
                for f in FIELDS[:4]:
                    np.testing.assert_allclose(days[d][k][f],old['daily'][str(d)][b][f])
            w=draws[:,users]
            w/=w.sum(1,keepdims=True)
            values=np.stack([a[:,:3] for a in out.values()],1)
            boot+=(w@values.reshape(len(users),-1).astype(np.float32))/len(ds)
            print(d,flush=True)
        names=list(out)
        boot=boot.reshape(len(draws),len(names),3)
        mean[window]={k:{f:float((np.mean if f in FIELDS[:3]+['length'] else np.sum)(
            [days[d][k][f] for d in ds])) for f in FIELDS} for k in names}
        ci[window]={}
        for kind in ['direct_','hot_']:
            for lhs,rhs in [(a,'base') for a in modes[1:]]+PAIRS:
                if lhs not in modes or rhs not in modes:continue
                diff=boot[:,names.index(kind+lhs)]-boot[:,names.index(kind+rhs)]
                ci[window][kind+lhs+'-vs-'+rhs]=np.quantile(diff,[.025,.975],axis=0).T.tolist()
    name='tower_ablation' if modes==MODES and len(windows)==2 else 'tower_partial'
    (ROOT/f'{name}.json').write_text(json.dumps(dict(summary=mean,ci=ci,daily=days,seeds=meta),
        indent=2,allow_nan=False))


if __name__=='__main__':
    run(sys.argv[2:] or MODES,['april'] if 'partial' in sys.argv else ['april','may'])
