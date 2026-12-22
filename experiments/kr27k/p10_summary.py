"""Macro metrics. Paired Poisson bootstrap clusters all dates and both seeds by user."""
import json
import numpy as np
from clipflow.ranking.coarse.screen import R,N,HOLD,SEEDS,SOURCES
from clipflow.ranking.coarse.candidates import D

def bootstrap():
    rng=np.random.default_rng(20261218)
    arms=['base','tree0','tree50','dcn0','dcn50']
    users=np.zeros((N,len(HOLD)))
    diffs=np.zeros((N,len(HOLD),5,3))
    for i,d in enumerate(HOLD):
        for s in SEEDS:
            with np.load(R/f'cpu_paired_{d}_{s}.npz') as f:
                u=f['u']
                users[u,i]+=.5
                values=np.stack([f[k] for k in arms],1)
                diffs[u,i,:4]+=.5*(values[:,1:]-values[:,:1])
                diffs[u,i,4]+=.5*(values[:,3]-values[:,1])
    out=[]
    for _ in range(20):
        w=rng.poisson(1.,(100,N)).astype(float)
        out.append(((w@diffs.reshape(N,-1)).reshape(100,len(HOLD),5,3)/(w@users)[:,:,None,None]).mean(1))
    ci=np.quantile(np.concatenate(out),[.025,.975],axis=0)
    return dict(zip(arms[1:]+['dcn0_minus_tree0'],ci.transpose(1,2,0).tolist()))

def main():
    read=lambda name:json.loads((R/(name+'.json')).read_text())
    stems=[f'{d}_{s}' for d in HOLD for s in SEEDS]
    raw=[read('cpu_eval_'+stem) for stem in stems]
    result=dict(sources=SOURCES,intervals=bootstrap(),arms={},data={f'{d}_{s}':read(f'{d}_{s}') for d in D for s in SEEDS})
    for key in raw[0]['arms']:
        rows=[r['arms'][key] for r in raw]
        a=np.array([v['metrics'] for v in rows])
        row=dict(mean=a.mean(0).tolist(),daily=a.reshape(4,2,3).mean(1).tolist(),
                 seed=a.reshape(4,2,3).mean(0).tolist(),matched=np.mean([v['matched'] for v in rows],0).tolist(),
                 archive=np.mean([read('eval_'+stem)['arms'][key]['metrics'] for stem in stems],0).tolist(),
                 swaps=sum(v['swaps'] for v in rows)/2/102320)
        for k in ('hundred','ten'):
            row[k]={j:(np.sum([v[k][j] for v in rows],0)/2).tolist() for j in rows[0][k]}
        result['arms'][key]=row
        print(key,row['mean'],row['hundred'],row['ten'])
    print(result['intervals'])
    (R/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
