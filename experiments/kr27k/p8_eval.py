"""Replay every locked development contrast; comparisons relative to each stage's parent."""
import json,sys
import numpy as np
import torch
from experiments.kr27k.p8 import BASE,OLD,R,SEEDS,TR,VA,GROUPS,path,p,model,prep,setup,digest,predict,wait_until
from experiments.kr27k.p8_task import TASKS
from clipflow.data.slates import HOLD
from experiments.kr27k.p5r_eval import measure,attribution,intervals
from experiments.kr27k.p6_eval import choose

KEYS=[BASE,*sum(GROUPS.values(),[]),*TASKS]

def freeze():
    locks={g:json.loads((R/f'lock_{g}.json').read_text()) for g in [*GROUPS,'task']}
    keys={}
    for key in KEYS:
        rows=[json.loads(path(key,s).with_suffix('.json').read_text()) for s in SEEDS]
        assert all(r['train']==TR and r['val']==VA for r in rows)
        cfg=rows[0].get('config',dict(time='off',loss='ce'))
        assert rows[1].get('config',cfg)==cfg
        epoch,mean=choose([r['curve'] for r in rows])
        for i,s in enumerate(SEEDS):
            f=path(key,s)
            for ep,h in enumerate(rows[i]['hashes']):
                assert digest(f.parent/f'{f.name}_{ep}.pt')==h
        keys[key]=dict(config=cfg,epoch=epoch+1,curve=mean.mean(1).tolist(),hashes=[r['hashes'] for r in rows],
                       params=rows[0]['params'],peak=max(r['peak'] for r in rows))
    return dict(locks=locks,keys=keys)

def infer(s,manifest):
    setup()
    data=[p.load(d,s) for d in HOLD]
    ref=None
    for key,z in manifest['keys'].items():
        for ep in sorted({1,z['epoch']-1}):
            f=path(key,s)
            ck=f.parent/f'{f.name}_{ep}.pt'
            assert digest(ck)==z['hashes'][SEEDS.index(s)][ep]
            weights,mu,sd=torch.load(ck,map_location='cpu',weights_only=True)
            if ref is None:
                ref=(mu,sd)
                batch=[prep(v,mu.numpy(),sd.numpy()) for v in data]
            for a,b in zip(ref,(mu,sd)):torch.testing.assert_close(a,b,rtol=0,atol=0)
            m=model(z['config'],s)
            m.load_state_dict(weights)
            for d,v in zip(HOLD,batch):
                scores=predict(m,v)
                if key==BASE:
                    np.testing.assert_allclose(scores,np.load(OLD/f'z_{BASE}_{s}_{ep}_{d}.npy'),rtol=1e-5,atol=1e-5)
                np.save(R/f'z_{key}_{s}_{ep}_{d}.npy',scores)
            del m
            print('scored',key,s,ep+1)
    (R/f'done{s}').write_text(digest(R/'manifest.json'))

def aggregate(manifest):
    modes=['fixed','selected']
    raw={m:{} for m in modes}
    panels={m:{key:np.zeros((p.N,8,2)) for key in KEYS} for m in modes}
    active=np.zeros((p.N,8))
    for j,(s,d) in enumerate((s,d) for s in SEEDS for d in HOLD):
        assert (R/f'done{s}').read_text()==digest(R/'manifest.json')
        v=p.load(d,s)
        route=attribution(v,d)
        u=v['u']
        active[u,j]=1
        for mode in modes:
            day=raw[mode][f'{d}_{s}']={}
            for k in KEYS:
                ep=1 if mode=='fixed' else manifest['keys'][k]['epoch']-1
                z=np.load(R/f'z_{k}_{s}_{ep}_{d}.npy')
                m,day[k]=measure(z,v,route)
                panels[mode][k][u,j]=m[:,1:]
        print('aggregated',d,s)
    for mode in modes:
        refs={v['parent'] for v in manifest['locks'].values()}|{'mmoe_only','ple_only','shared','random_source','rank20'}
        ci=intervals(panels[mode],active,refs)
        avg={}
        for k in KEYS:
            rows=[d[k] for d in raw[mode].values()]
            avg[k]={n:np.mean([v[n] for v in rows],0).tolist() for n in ['metrics','top1','bands']}
            avg[k]['sources']={n:(np.sum([v['sources'][n] for v in rows],0)/2).tolist() for n in rows[0]['sources']}
        assert np.ptp([v['metrics'][0] for v in avg.values()])==0
        (R/f'{mode}.json').write_text(json.dumps(dict(avg=avg,daily=raw[mode],ci=ci),indent=2,allow_nan=False))
    print('finished')

if __name__=='__main__':
    if sys.argv[1]=='freeze':
        wait_until(lambda:(R/'lock_task.json').exists())
        doc=freeze()
        print({k:v['winner'] for k,v in doc['locks'].items()})
        f=R/'manifest.tmp'
        f.write_text(json.dumps(doc,indent=2))
        f.replace(R/'manifest.json')
        wait_until(lambda:all((R/f'done{s}').exists() for s in SEEDS))
        aggregate(doc)
    else:
        wait_until(lambda:(R/'manifest.json').exists())
        infer(int(sys.argv[1]),json.loads((R/'manifest.json').read_text()))
