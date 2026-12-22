"""Aggregate P11 and paired bootstrap by user across seeds and dates."""
import json
import numpy as np
from experiments.kr27k.p11 import Q,SEEDS,HOLD,ROUTES,FAMILIES,ROUTE_ARMS,VA
from experiments.kr27k.p11_eval import EVAL
from clipflow.data.partition import N
from experiments.kr27k.p5_eval import SOURCES

def read(k):
    return json.loads((Q/f'{k}.json').read_text())

def summarize(k):
    data=[read(f'result_{k}_{s}_{d}') for d in HOLD for s in SEEDS]
    arms={}
    for a in EVAL:
        rows=[v['arms'][a] for v in data]
        x=np.array([r['metrics'] for r in rows]).reshape(len(HOLD),len(SEEDS),3)
        y=np.array([v['arms']['frozen']['metrics'] for v in data]).reshape(x.shape)
        assert np.array_equal(x[:,:,0],y[:,:,0])
        def counts(items):
            return {key:(np.sum([item[key] for item in items],0)/2).tolist() for key in items[0]}
        arms[a]=dict(mean=x.mean((0,1)).tolist(),daily=x.mean(1).tolist(),seed=x.mean(0).tolist(),
                     wins=(x>y).sum((0,1)).tolist(),top1=float(np.mean([v['top1'] for v in rows])),
                     **{key:counts([v[key] for v in rows]) for key in ('top','gain','lost')})
        assert arms[a]['top']['total']==arms['frozen']['top']['total']+arms[a]['gain']['total']-arms[a]['lost']['total']
    return dict(arms=arms,pool=counts([v['pool'] for v in data]))

def boot(pairs):
    keys=list(dict.fromkeys(j for pair in pairs for j in pair))
    users=np.zeros((N,len(HOLD)))
    values=np.zeros((N,len(HOLD),len(keys),2))
    for i,d in enumerate(HOLD):
        for s in SEEDS:
            for k in ROUTES:
                with np.load(Q/f'pair_{k}_{s}_{d}.npz') as f:
                    if k=='tree':
                        u=f['u']
                        users[u,i]+=.5
                    else:np.testing.assert_array_equal(u,f['u'])
                    for j,(kind,arm) in enumerate(keys):
                        if k==kind:values[u,i,j]+=.5*f[arm][:,1:]
    rng=np.random.default_rng(20261218)
    out=[]
    for _ in range(20):
        w=rng.poisson(1.,(100,N)).astype(float)
        v=(w@values.reshape(N,-1)).reshape(100,len(HOLD),len(keys),2)
        out.append((v/(w@users)[:,:,None,None]).mean(1))
    v=np.concatenate(out)
    result={}
    for a,b in pairs:
        diff=values[:,:,keys.index(a)]-values[:,:,keys.index(b)]
        means=diff.sum(0)/users.sum(0)[:,None]
        dist=v[:,keys.index(a)]-v[:,keys.index(b)]
        result['/'.join(a)+' - '+'/'.join(b)]=dict(daily=means.tolist(),mean=means.mean(0).tolist(),
                           ci=np.quantile(dist,[.025,.975],axis=0).T.tolist())
    return result

if __name__=='__main__':
    lock=read('lock')
    result=dict(sources=SOURCES,lock=lock)
    pairs=[]
    for k in ROUTES:
        result[k]=summarize(k)
        winner=lock[k]['winner']
        for a,b in [('align','old'),('route','align'),('score','route'),('lite','score'),('blend','coarse'),
                    (winner,'coarse'),(winner,'blend'),
                    *[(a,'frozen') for a in EVAL[1:]],*[(a,'lite') for a in FAMILIES[1:]],
                    *[(a,'route') for a in ROUTE_ARMS[1:]],*[(winner,a) for a in ('align','route','lite')]]:
            if a!=b:pairs.append(((k,a),(k,b)))
        print(k,winner)
        for a,r in result[k]['arms'].items():
            print(a,np.round(r['mean'],7),r['wins'][1:],r['top']['total'],r['top']['outside'],r['top']['sources'][2])
    pairs.append((('dcn',lock['dcn']['winner']),('tree',lock['tree']['winner'])))
    for a in ['coarse','blend','frozen',lock['dcn']['winner']]:
        pairs.append((('dcn',a),('tree','frozen')))
    result['contrasts']=boot(pairs)
    (Q/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
