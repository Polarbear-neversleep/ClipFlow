"""Forward selection of fusion policies on frozen 100-way lists."""
import json
import sys
import numpy as np
from clipflow.ranking.scores import OUT, SEEDS, VA, HOLD
from clipflow.ranking.fine.baseline import metrics, N

WEIGHTS = [.5, .3, .4, .6, .7]
CONFIG = {'fixed': WEIGHTS, 'gate': [.01, .1, 1.],
          'source': [.25, .5, 1.], 'joint': [.25, .5, 1.],
          'bonus': [.025, .05, .1, .2]}


def norm(values):
    return (values-values.mean(1,keepdims=True))/values.std(1,keepdims=True).clip(1e-6)


def load(day,seed):
    assert day in VA+HOLD and seed in SEEDS
    with np.load(OUT/f'{day}_{seed}.npz') as file:
        data=dict(file)
    fine,coarse=map(norm,[data['fine'],data['coarse']])
    outside=data['outside']
    base=.5*(fine+coarse)
    data.update(base=base,diff=coarse-fine,group=data['source']+6*outside)
    features=[*data['history'].T,(fine*coarse).mean(1),outside.mean(1)]
    for scores in (fine,coarse):
        order=np.argsort(-scores,kind='stable')[:,:10]
        head=np.take_along_axis(scores,order,1)
        features.extend([head[:,0]-head[:,1],head[:,0]-head[:,-1],
                         np.take_along_axis(outside,order,1).mean(1)])
    data['features']=np.column_stack(features)
    return data


def fit(days,seed):
    assert days and set(days)<=set(VA)
    inputs=[]
    targets=[]
    observed=np.zeros(12)
    expected=np.zeros(12)
    for day in days:
        data=load(day,seed)
        truth=data['truth']
        inputs.append(data['features'])
        gains=[]
        for weight in WEIGHTS:
            scores=data['base']+(weight-.5)*data['diff']
            mat=metrics(truth,data['size'],np.argsort(-scores,kind='stable'))
            gains.append(mat[:,1]/.005+mat[:,2]/.05)
        targets.append(np.stack(gains,1)-gains[0][:,None])
        mass=truth.sum(1,keepdims=True)
        probs=np.exp(data['base']-data['base'].max(1,keepdims=True))
        probs/=probs.sum(1,keepdims=True)
        for totals,weights in [(observed,truth/mass.clip(1)),(expected,probs*(mass>0))]:
            totals+=np.bincount(data['group'].ravel(),weights.ravel(),minlength=12)
    features=np.concatenate(inputs).astype(float)
    reward=np.concatenate(targets)
    mean=features.mean(0)
    scale=features.std(0).clip(.001)
    design=((features-mean)/scale).clip(-4,4)
    model=dict(mean=mean.tolist(),scale=scale.tolist(),bias=reward.mean(0).tolist(),
               offsets=np.log((observed+100)/(expected+100)).clip(-.5,.5).tolist())
    for penalty in CONFIG['gate']:
        matrix=design.T@design+penalty*len(design)*np.eye(design.shape[1])
        model[str(penalty)]=np.linalg.solve(matrix,design.T@(reward-reward.mean(0))).tolist()
    return model


def predict(data,model,kind,value,gate=.1):
    base=data['base']
    if kind=='equal':return base
    if kind=='fixed':return base+(value-.5)*data['diff']
    if kind=='bonus':return base+value*data['outside']
    if kind in ('gate','joint'):
        features=((data['features']-model['mean'])/model['scale']).clip(-4,4)
        utility=features@model[str(value if kind=='gate' else gate)]+model['bias']
        weight=np.array(WEIGHTS)[utility.argmax(1)]
        base=base+(weight[:,None]-.5)*data['diff']
    if kind in ('source','joint'):
        base=base+value*np.asarray(model['offsets'])[data['group']]
    return base


def evaluate(data,scores):
    order=np.argsort(-scores,kind='stable')
    truth=data['truth']
    selected=np.zeros_like(truth)
    np.put_along_axis(selected,order[:,:10],True,1)
    hits=selected&truth
    return metrics(truth,data['size'],order),hits,np.take_along_axis(truth,order[:,:1],1).mean()


def select():
    folds=[]
    for index,day in enumerate(VA[1:],1):
        for seed in SEEDS:
            folds.append((load(day,seed),fit(VA[:index],seed)))
    chosen={}
    curves={}
    for kind,grid in CONFIG.items():
        rows=[]
        for value in grid:
            records=[]
            for data,model in folds:
                mat,hits,_=evaluate(data,predict(data,model,kind,value,chosen.get('gate',.1)))
                records.append([*mat.mean(0)[1:],int((hits&data['outside']).sum())])
            rows.append(np.mean(records,0).tolist())
        curves[kind]=rows
        if kind=='bonus':
            baseline=curves['fixed'][0]
            eligible=[idx for idx,row in enumerate(rows) if row[0]>=baseline[0] and row[1]>=baseline[1]]
            chosen[kind]=grid[max(eligible,key=lambda idx:rows[idx][2])] if eligible else grid[0]
        else:
            chosen[kind]=grid[int(np.argmax([row[0]/.005+row[1]/.05 for row in rows]))]
        print(kind,chosen[kind],rows)
    result=dict(chosen=chosen,curves=curves,grid=CONFIG,models={str(seed):fit(VA,seed) for seed in SEEDS})
    path=OUT/'lock.json'
    if path.exists():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2,allow_nan=False))


def replay():
    lock=json.loads((OUT/'lock.json').read_text())
    chosen={'equal':0,**lock['chosen']}
    counts=np.zeros((N,len(HOLD)))
    changes=np.zeros((N,len(HOLD),len(chosen),3))
    daily={}
    for index,day in enumerate(HOLD):
        for seed in SEEDS:
            data=load(day,seed)
            users=data['user']
            counts[users,index]+=.5
            rows={}
            for pos,(kind,value) in enumerate(chosen.items()):
                scores=predict(data,lock['models'][str(seed)],kind,value,chosen['gate'])
                mat,hits,first=evaluate(data,scores)
                outside=hits&data['outside']
                if kind=='equal':
                    ref=mat
                    baseline=hits
                changes[users,index,pos,:2]+=.5*(mat[:,1:]-ref[:,1:])
                changes[users,index,pos,2]+=.5*(outside.sum(1)-(baseline&data['outside']).sum(1))
                rows[kind]=dict(metrics=mat.mean(0).tolist(),first=float(first),total=int(hits.sum()),
                    outside=int(outside.sum()),tower=int((hits&(data['source']==2)).sum()),
                    gain=int((hits&~baseline).sum()),lost=int((baseline&~hits).sum()))
            daily[f'{day}_{seed}']=rows
    rng=np.random.default_rng(20261218)
    draws=[]
    for _ in range(20):
        weights=rng.poisson(1.,(100,N)).astype(float)
        draws.append(((weights@changes.reshape(N,-1)).reshape(100,len(HOLD),len(chosen),3)/
                      (weights@counts)[:,:,None,None]).mean(1))
    intervals=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    summary={}
    for pos,kind in enumerate(chosen):
        rows=[row[kind] for row in daily.values()]
        values=np.array([row['metrics'] for row in rows])
        if kind=='equal':base=values
        summary[kind]=dict(mean=values.mean(0).tolist(),wins=(values>base).sum(0).tolist(),
            first=float(np.mean([row['first'] for row in rows])),ci=intervals[:,pos].T.tolist(),
            **{key:sum(row[key] for row in rows)/2 for key in ('total','outside','tower','gain','lost')})
        print(kind,summary[kind])
    (OUT/'summary.json').write_text(json.dumps(dict(summary=summary,daily=daily),indent=2,allow_nan=False))


if __name__=='__main__':
    {'select':select,'replay':replay}[sys.argv[1]]()
