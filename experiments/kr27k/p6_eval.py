"""Require complete April curves before forward replay. No per-seed optimization."""
import sys,json,time
import numpy as np
import torch
from clipflow.ranking.fine.selection import OUT,TR,VA,SEEDS,ARMS,KINDS,GRID,STRUCT,EPOCHS,make,p,arrays,adapt,predict,setup,digest,P,HOLD
from experiments.kr27k.p5r_eval import measure,intervals,attribution

def choose(curves):
    # days equally weighted, seeds equally weighted. Ties prefer the earlier step.
    mean=np.asarray(curves).mean(0)
    assert mean.shape==(EPOCHS,len(VA),3) and np.isfinite(mean).all()
    return int(mean[:,:,2].mean(1).argmax()),mean

def lock():
    manifest={}
    data_hash=digest(P/'audit.json')
    for k,a in ARMS:
        name=k+'_'+a
        rows=[json.loads((OUT/f'{name}_{s}.json').read_text()) for s in SEEDS]
        assert all(x['train']==TR and x['val']==VA and x['data_hash']==data_hash for x in rows)
        epoch,mean=choose([x['curve'] for x in rows])
        hashes=[x['hashes'][epoch] for x in rows]
        for i,s in enumerate(SEEDS):
            assert digest(OUT/f'{name}_{s}_{epoch}.pt')==hashes[i]
        manifest[name]=dict(epoch=epoch+1,val=mean[epoch].mean(0).tolist(),daily=mean[epoch].tolist(),sha=hashes)
    def best(k,arms):
        return max((k+'_'+a for a in arms),key=lambda name:manifest[name]['val'][2])
    picks={k:best(k,GRID) for k in KINDS}
    extra=best('hy',['slow50',*[a for a in STRUCT if a!='no_decode']])
    return dict(picks=picks,structure=extra,arms=manifest)

def evaluate(config,s):
    setup()
    raw=[p.load(d,s) for d in HOLD]
    routes=[attribution(v,d) for v,d in zip(raw,HOLD)]
    current={}
    for k,a in ARMS:
        name=k+'_'+a
        info=config['arms'][name]
        ep=info['epoch']-1
        ck=OUT/f'{name}_{s}_{ep}.pt'
        assert digest(ck)==info['sha'][SEEDS.index(s)]
        model=make(k,a)
        state,mu,sd=torch.load(ck,weights_only=True,map_location='cpu')
        model.load_state_dict(state)
        if k not in current:current[k]=(mu,sd)
        for x,y in zip(current[k],(mu,sd)):torch.testing.assert_close(x,y,atol=0,rtol=0)
        for d,v,route in zip(HOLD,raw,routes):
            file=OUT/f'pred_{name}_{s}_{d}.npy'
            z=predict(model,adapt(arrays(v,mu.numpy(),sd.numpy()),k,a))
            np.save(file,z)
        del model,state
        print('scored',name,s)
    (OUT/f'complete_{s}').write_text(digest(OUT/'lock.json'))

def aggregate(config):
    names=list(config['arms'])
    active=np.zeros((p.N,8))
    panel={k:np.zeros((p.N,8,2)) for k in names}
    raw={}
    for j,(s,d) in enumerate((s,d) for s in SEEDS for d in HOLD):
        assert (OUT/f'complete_{s}').read_text()==digest(OUT/'lock.json')
        v=p.load(d,s)
        route=attribution(v,d)
        u=v['u']
        row=raw[f'{d}_{s}']={}
        active[u,j]=1
        for k in names:
            z=np.load(OUT/f'pred_{k}_{s}_{d}.npy')
            m,row[k]=measure(z,v,route)
            panel[k][u,j]=m[:,1:]
        print('read',d,s)
    avg={}
    for k in names:
        rows=[r[k] for r in raw.values()]
        avg[k]={key:np.mean([r[key] for r in rows],0).tolist() for key in ('metrics','top1','bands')}
        avg[k]['sources']={key:(np.sum([r['sources'][key] for r in rows],0)/2).tolist() for key in rows[0]['sources']}
    assert np.ptp([r['metrics'][0] for r in avg.values()])==0
    refs=set(config['picks'].values())|{'hy_slow50','hy_fast50','hy_cos','din_fast50','long_fast50'}
    ci=intervals(panel,active,refs)
    (OUT/'result.json').write_text(json.dumps(dict(avg=avg,daily=raw,ci=ci),indent=2,allow_nan=False))
    print('finished')

def wait_until(check):
    deadline=time.monotonic()+10800
    while not check():
        if time.monotonic()>deadline:raise TimeoutError
        time.sleep(20)

if __name__=='__main__':
    job=sys.argv[1]
    if job=='lock':
        wait_until(lambda:all((OUT/f'{k}_{a}_{s}.json').exists() for k,a in ARMS for s in SEEDS))
        config=lock()
        print(config['picks'],config['structure'])
        tmp=OUT/'lock.tmp'
        tmp.write_text(json.dumps(config,indent=2,allow_nan=False))
        tmp.replace(OUT/'lock.json')
        wait_until(lambda:all((OUT/f'complete_{s}').exists() for s in SEEDS))
        aggregate(config)
    else:
        wait_until(lambda:(OUT/'lock.json').exists())
        evaluate(json.loads((OUT/'lock.json').read_text()),int(job))
