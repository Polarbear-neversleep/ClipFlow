"""Evaluate a frozen set of policies once. Compare all additions with their own anchor."""
import hashlib,json,sys
import numpy as np
import torch
from clipflow.retrieval.gate import DIR,LOCK,GRID,TEST,FIT,TUNE,replay,choose,SEEDS,score,OUT,N,fresh_list,credit
from clipflow.retrieval.compare import FIELDS
from experiments.kr27k.p4_negative_eval import metrics


def load_lock(expected):
    digest=hashlib.sha256(LOCK.read_bytes()).hexdigest()
    assert digest==expected
    lock=json.loads(LOCK.read_text())
    assert [lock[k] for k in ('fit','tune','test','grid')]==[FIT,TUNE,TEST,GRID]
    return lock


def apply(slate,name,cfg):
    kind=name.split('_')[0]
    if name in cfg['gates']:
        w=np.array(GRID)[choose(slate.x,cfg['gates'][name])]
    else:
        w=np.full(len(slate.x),float(name.split('_')[-1]))
    _,pool=slate.pool(kind,w)
    effective=w if kind=='raw' else w*slate.ratio.cpu().numpy().ravel()
    return pool,[np.quantile(a,[0,.1,.5,.9,1]).tolist() for a in (w,effective)]


def evaluate(slate,cfg):
    d=slate.day
    with np.load(OUT/f'cpu{d}.npz') as f:
        np.testing.assert_array_equal(slate.users,f['users'])
        raw_cf,raw_tr=f['cf'],f['tr']
    cf,tr=[fresh_list(a,slate.heat) for a in (raw_cf,raw_tr)]
    arms={'old':'raw_0.25','half':'raw_0.5',**cfg['best']}
    winner=next(k for k,v in cfg['best'].items() if v==cfg['winner'])
    pools={}
    ranges={}
    for arm,name in arms.items():
        base,ranges[arm]=apply(slate,name,cfg)
        pools[arm]=base
        for suffix,extra in [('cf',[cf]),('tr',[tr]),('pair',[cf,tr])]:
            _,mixed=score([base,*extra],slate.off,slate.truth,1,5,emit=True)
            np.testing.assert_array_equal(mixed[:,:10],base[:,:10])
            assert (np.diff(np.sort(mixed,axis=1),axis=1)>0).all()
            pools[arm+'+'+suffix]=mixed
    desc={}
    def delta(a,b):
        return score([pools[b],pools[a]],slate.off,slate.truth)

    results={}
    def add(key,a,b):
        z=delta(a,b)
        point=metrics(z,self_score[b])
        point['net100']=point['gain100']-point['loss100']
        point['net10']=point['gain10']-point['loss10']
        desc[key]=point
        results[key]=z[:,:3]-self_score[b][:,:3]

    self_score={k:delta(k,k) for k in pools}
    for k in arms:
        add(k,k,'old')
        add(k+'+pair',k+'+pair','old+pair')
        for suffix in ('cf','tr','pair'):
            add(k+':'+suffix,k+'+'+suffix,k)
    for a,b in [('raw_gate','raw'),('z_gate','z'),('z','raw'),(winner,'half')]:
        add(a+'-vs-'+b,a,b)
    by_route=credit(pools[winner],pools[winner+'+pair'],raw_cf,raw_tr,slate.off,slate.truth)
    name=DIR/f'pool_{d}_{slate.seed}.npz'
    np.savez(name,users=slate.users,old=pools['old+pair'],winner=pools[winner+'+pair'],anchor=pools[winner])
    return desc,results,ranges,by_route


def run(expected):
    cfg=load_lock(expected)
    daily,weights,sources,per_seed={},{},{},{}
    days={}
    for slate in replay(TEST):
        d,s=slate.day,slate.seed
        desc,results,ranges,by_route=evaluate(slate,cfg)
        per_seed.setdefault(d,{})[s]=desc
        weights.setdefault(d,{})[s]=ranges
        sources.setdefault(d,{})[s]=by_route
        names=list(results)
        if d not in days:
            days[d]=[slate.users,0]
        np.testing.assert_array_equal(days[d][0],slate.users)
        days[d][1]+=np.stack(list(results.values()),1)/len(SEEDS)
        print('validated',d,s,flush=True)
    fields=FIELDS+['net100','net10']
    for d in TEST:
        assert set(per_seed[d])==set(SEEDS)
        daily[d]={k:{f:float(np.mean([per_seed[d][s][k][f] for s in SEEDS]))
                     for f in fields} for k in names}
    summary={k:{f:float((np.mean if f in FIELDS[:3]+['length'] else np.sum)(
        [daily[d][k][f] for d in TEST])) for f in fields} for k in names}
    rng=np.random.default_rng(2026)
    blocks=[]
    # Sample a user once per draw across all dates, keeping the daily denominators.
    for _ in range(10):
        count=rng.multinomial(N,np.full(N,1/N),size=150).astype(np.float32)
        b=0
        for users,x in days.values():
            w=count[:,users]
            w/=w.sum(1,keepdims=True)
            b+=(w@x.reshape(len(users),-1).astype(np.float32))/len(TEST)
        blocks.append(b.reshape(len(count),len(names),3))
    ci=dict(zip(names,np.quantile(np.concatenate(blocks),[.025,.975],axis=0).transpose(1,2,0).tolist()))
    out=dict(hash=expected,summary=summary,daily=daily,seeds=per_seed,weights=weights,credit=sources,ci=ci)
    (DIR/'independent.json').write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.24)
    with torch.inference_mode():
        run(sys.argv[1])
