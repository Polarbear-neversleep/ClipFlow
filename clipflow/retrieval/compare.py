"""Paired retrieval replay. Daily means and four-day total event counts."""
import ctypes as ct
import json,sys
import numpy as np
from clipflow.retrieval.sparse import OUT,positive,DAYS,M,ROOT
from clipflow.retrieval.popular import WINDOWS

FIELDS='r100 r10 n10 hits100 gain100 hits10 gain10 outside_to10 hit_lists length loss100 loss10'.split()

def score(lists,off,truth,mode=0,quota=0,emit=False):
    assert 2<=len(lists)<=4 and 0<=quota<=90
    rows=np.ascontiguousarray(lists,dtype=np.int32)
    k,n,c=rows.shape
    assert c==100 and (rows[0]>=0).all()
    off=np.ascontiguousarray(off,np.int32)
    truth=np.ascontiguousarray(truth,np.int32)
    assert off.shape==(n+1,) and off[0]==0 and off[-1]==len(truth) and (np.diff(off)>0).all()
    res=np.zeros((n,10))
    chosen=np.full((n,100),-1,np.int32) if emit else None
    fn=ct.CDLL(str((OUT/'compare.so').resolve())).evaluate
    fn.restype=None
    fn.argtypes=[ct.c_int]*4+[ct.c_void_p]*5
    fn(n,k,mode,quota,*(a.ctypes.data for a in (rows,off,truth,res)),chosen.ctypes.data if emit else None)
    if mode:
        assert (res[:,-1]==100).all()
    return (res,chosen) if emit else res


def fresh_list(route,heat):
    # Only reorder the 100 original suggestions. No future labels or new retrieval.
    w=heat[route.clip(min=0)]/(10+np.arange(100))
    order=np.argsort(-np.where(route>=0,w,-1),axis=1,kind='stable')
    return np.take_along_axis(route,order,axis=1)


def credit(anchor,mixed,cf,tr,off,truth):
    # Fraction-free source attribution. Shared means both sources contained this new hit.
    def keys(pool):
        return (np.arange(len(pool),dtype=np.int64)[:,None]*M+pool).ravel()
    def membership(v,table):
        a=keys(table)
        a=np.sort(a[table.ravel()>=0])
        return a[np.searchsorted(a,v).clip(max=len(a)-1)]==v
    gt=np.repeat(np.arange(len(anchor),dtype=np.int64),np.diff(off))*M+truth
    def positives(pool):
        x=keys(pool)
        return x[gt[np.searchsorted(gt,x).clip(max=len(gt)-1)]==x]
    added=np.setdiff1d(positives(mixed),positives(anchor))
    lost=np.setdiff1d(positives(anchor),positives(mixed))
    src=membership(added,cf).astype(int)+2*membership(added,tr)
    assert (src>0).all()
    return dict(cf_only=int((src==1).sum()),transition_only=int((src==2).sum()),
                shared=int((src==3).sum()),added=len(added),lost=len(lost))


def day(d,tower,heat):
    u,v,_=positive(d)
    code=np.unique(u.astype(np.int64)*M+v)
    users,size=np.unique(code//M,return_counts=True)
    off=np.r_[0,size.cumsum()]
    truth=code%M
    with np.load(ROOT/f'rule_{d}.npz') as p,np.load(OUT/f'cpu{d}.npz') as a:
        for b in (p,a):np.testing.assert_array_equal(b['users'],users)
        base,cf,tr=p['pool'],a['cf'],a['tr']
    rows={}
    def record(name,*sources,mode=0,q=0):
        z=score([base,*sources],off,truth,mode,q)
        if name in rows:z=(rows[name]+z)/2
        rows[name]=z
    record('rule',base)
    pure=np.load(OUT/f'heat{d}.npy')
    fcf,ftr=fresh_list(cf,heat),fresh_list(tr,heat)
    for q in (1,5,10):
        record('heat_'+str(q),pure,mode=1,q=q)
        record('mixed_fresh'+str(q),fcf,ftr,mode=1,q=q)
    record('reverse_fresh10',ftr,fcf,mode=1,q=10)
    for name,route in [('cf',cf),('transition',tr)]:
        record(name,route)
        record(name+'_10',route,mode=1,q=10)
        record(name+'_rrf',route,mode=2)
        record(name+'_evidence',route,mode=4)
        fresh=fresh_list(route,heat)
        for q in (1,5,10):
            if q!=10:record(name+'_'+str(q),route,mode=1,q=q)
            record(name+'_fresh'+str(q),fresh,mode=1,q=q)
    for q in (5,10,20):
        record('pair_'+str(q),cf,tr,mode=1,q=q)
    record('pair_rrf',cf,tr,mode=2)
    record('pair_evidence',cf,tr,mode=4)
    details={}
    _,mixed=score([base,fcf,ftr],off,truth,1,5,emit=True)
    details['cpu_credit']=credit(base,mixed,cf,tr,off,truth)
    assert details['cpu_credit']['added']==rows['mixed_fresh5'][:,4].sum()
    if tower:
        for seed in (42,2026):
            for mode in ('base','time'):
                with np.load(OUT/f'tower{d}_{seed}_{mode}.npz') as f:
                    np.testing.assert_array_equal(users,f['users'])
                    raw,hot=f['top'],f['hot']
                    details[f'{seed}_{mode}']=dict(loss=f['loss'].tolist(),catalog=int(f['catalog']))
                for b in (raw,hot):
                    assert (np.diff(np.sort(b,axis=1),axis=1)>0).all()
                record(mode,raw)
                record(mode+'_10',raw,mode=1,q=10)
                record(mode+'_hot',hot,mode=3)
                record(mode+'_evidence',raw,mode=4)
                record(mode+'_all',cf,tr,raw,mode=1,q=10)
                record(mode+'_fresh5',fresh_list(raw,heat),mode=1,q=5)
                record(mode+'_hot_cf',hot,fcf,mode=5,q=5)
                record(mode+'_hot_pair',hot,fcf,ftr,mode=5,q=10)
                record(mode+'_hot_pair5',hot,fcf,ftr,mode=5,q=5)
                record(mode+'_hot_pair5_seed'+str(seed),hot,fcf,ftr,mode=5,q=5)
                if mode in ('base','time'):
                    _,anchor=score([base,hot],off,truth,3,emit=True)
                    _,mixed=score([base,hot,fcf,ftr],off,truth,5,5,emit=True)
                    np.testing.assert_array_equal(anchor[:,:10],mixed[:,:10])
                    details[f'{seed}_{mode}']['credit']=credit(anchor,mixed,cf,tr,off,truth)
                    np.savez(OUT/f'pair5_{mode}_{d}_{seed}.npz',users=users,anchor=anchor,pool=mixed)
                record(mode+'_hot_pair_seed'+str(seed),hot,fcf,ftr,mode=5,q=10)
                record(mode+'_rrf',cf,tr,raw,mode=2)
                record(mode+'_seed'+str(seed),hot,mode=3)
    ref=rows['rule']
    out={}
    for name,z in rows.items():
        a=z.sum(0)
        a[[0,1,2,9]]/=len(users)
        out[name]=dict(zip(FIELDS,[*a,ref[:,3].sum()-a[3]+a[4],ref[:,5].sum()-a[5]+a[6]]))
    check=json.loads((ROOT/'rules.json').read_text())['daily'][str(d)]['author']
    np.testing.assert_allclose([out['rule'][key] for key in FIELDS[:4]],[check[key] for key in ('recall100','recall10','ndcg10','hits')])
    return out,users,np.stack([a[:,:3] for a in rows.values()],1),details


def run(tower):
    daily,meta,summary,interval={},{},{},{}
    recent={}
    for window,days in WINDOWS.items():
        rng=np.random.default_rng(42)
        draws=rng.multinomial(27285,np.full(27285,1/27285),size=500).astype(np.float32)
        boot=0
        for d in days:
            recent={j:z for j,z in recent.items() if j>=d-7}
            for j in range(d-7,d):
                if j not in recent:
                    _,vv,tt=positive(j)
                    recent[j]=(vv,tt)
            from clipflow.data.partition import MS,OFFSET
            heat=np.zeros(M)
            for vv,tt in recent.values():
                np.add.at(heat,vv,np.exp2((tt-(d*MS-OFFSET))/10800000))
            daily[d],users,x,meta[d]=day(d,tower,heat)
            weights=draws[:,users]
            weights/=weights.sum(1,keepdims=True)
            boot+=(weights@(x-x[:,0:1]).reshape(len(x),-1).astype(np.float32))/len(days)
            print(d,flush=True)
        names=list(daily[d])
        summary[window]={k:{m:float((np.mean if m in FIELDS[:3]+['length'] else np.sum)([daily[t][k][m] for t in days])) for m in FIELDS} for k in names}
        interval[window]=dict(zip(names,np.quantile(boot.reshape(len(draws),len(names),3),[.025,.975],axis=0).transpose(1,2,0).tolist()))
        if tower:
            delta=boot.reshape(len(draws),len(names),3)
            for lhs,rhs in [('time_hot_pair5','base_hot_pair5'),('time_hot_pair5','time_hot'),('base_hot_pair5','base_hot'),('mixed_fresh5','heat_5')]:
                interval[window][lhs+'-vs-'+rhs]=np.quantile(delta[:,names.index(lhs)]-delta[:,names.index(rhs)],[.025,.975],axis=0).T.tolist()
    dest='multi_tower' if tower else 'multi_cpu'
    (ROOT/f'{dest}.json').write_text(json.dumps(dict(summary=summary,daily=daily,ci=interval,training=meta),indent=2,allow_nan=False))

if __name__=='__main__':
    run('tower' in sys.argv)
