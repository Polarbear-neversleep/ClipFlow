"""P7 primary: common epoch 2. Secondary: April mean-NDCG selection."""
import json,sys
import numpy as np
import torch
from clipflow.ranking.fine.lightweight import R,P,TR,VA,SEEDS,ARMS,tag,depth,digest,setup,p,build,adapt,arrays,predict
from experiments.kr27k.p6_eval import choose,wait_until
from experiments.kr27k.p5r_eval import measure,attribution,intervals
from clipflow.data.slates import HOLD

def lock():
    audit=json.loads((R/'audit.json').read_text())
    result={}
    for name in ARMS:
        rows=[]
        for s in SEEDS:
            f=tag(name,s)
            r=json.loads(f.with_suffix('.json').read_text())
            assert r['train']==TR and r['val']==VA and r['seed']==s and r['data_hash']==digest(P/'audit.json')
            if 'lists' in r:
                for field,key in [('likes','kept'),('like_lists','with_like'),('lists','lists'),('overlap','overlap')]:
                    assert r[field]==sum(audit[f'{d}_{s}'][key] for d in TR)
            for ep,h in enumerate(r['hashes']):
                assert digest(f.parent/f'{f.name}_{ep}.pt')==h
            rows.append(r)
        ep,mean=choose([r['curve'] for r in rows])
        result[name]=dict(epoch=ep+1,val=mean[ep].mean(0).tolist(),hashes=[r['hashes'] for r in rows],
                          params=rows[0]['params'],peak=max(r['peak'] for r in rows),steps=rows[0]['steps'])
    assert len({x['steps'] for x in result.values()})==1
    return result

def infer(cfg,s):
    setup()
    raw=[p.load(d,s) for d in HOLD]
    reference=None
    for name in ARMS:
        f=tag(name,s)
        for ep in sorted({1,cfg[name]['epoch']-1}):
            model=build(name,s)
            ck=f.parent/f'{f.name}_{ep}.pt'
            assert digest(ck)==cfg[name]['hashes'][SEEDS.index(s)][ep]
            state,mu,sd=torch.load(ck,map_location='cpu',weights_only=True)
            model.load_state_dict(state)
            if reference is None:reference=(mu,sd)
            for x,y in zip(reference,(mu,sd)):torch.testing.assert_close(x,y,atol=0,rtol=0)
            if hasattr(model,'like'):del model.like
            for d,v in zip(HOLD,raw):
                z=predict(model,adapt(arrays(v,mu.numpy(),sd.numpy()),'hy',f'slow{depth(name)}'))
                if f.parent!=R:
                    old=np.load(f.parent/f'pred_hy_slow{depth(name)}_{s}_{d}.npy')
                    np.testing.assert_allclose(z,old,atol=1e-5,rtol=1e-5)
                np.save(R/f'z_{name}_{s}_{ep}_{d}.npy',z)
            print('predicted',name,s,ep+1)
    (R/f'done_{s}').write_text(digest(R/'lock.json'))

def contrast(panel,n):
    f,l,fa,la=[panel[k+str(n)] for k in ['full','lite','fulllike','litelike']]
    return {'remove':l-f,'like':fa-f,'like_on_lite':la-l,'remove_with_like':la-fa,
            'joint':la-f,'interaction':(la-l)-(fa-f)}

def summarize(cfg):
    modes=['fixed','selected']
    active=np.zeros((p.N,8))
    panels={m:{a:np.zeros((p.N,8,2)) for a in ARMS} for m in modes}
    raw={m:{} for m in modes}
    for j,(s,d) in enumerate((s,d) for s in SEEDS for d in HOLD):
        assert (R/f'done_{s}').read_text()==digest(R/'lock.json')
        v=p.load(d,s)
        u=v['u']
        route=attribution(v,d)
        active[u,j]=1
        for mode in modes:
            row=raw[mode][f'{d}_{s}']={}
            for name in ARMS:
                ep=1 if mode=='fixed' else cfg[name]['epoch']-1
                z=np.load(R/f'z_{name}_{s}_{ep}_{d}.npy')
                m,row[name]=measure(z,v,route)
                panels[mode][name][u,j]=m[:,1:]
        print('read',d,s)
    for mode in modes:
        panel=panels[mode]
        diffs={'zero':np.zeros_like(panel['full100'])}
        for n in (100,200):
            for k,val in contrast(panel,n).items():diffs[k+str(n)]=val
        diffs['joint200_vs_100']=panel['litelike200']-panel['litelike100']
        ci=intervals(diffs,active,{'zero'})['zero']
        avg={}
        for name in ARMS:
            rows=[d[name] for d in raw[mode].values()]
            avg[name]={k:np.mean([d[k] for d in rows],0).tolist() for k in ('metrics','top1','bands')}
            avg[name]['sources']={k:(np.sum([d['sources'][k] for d in rows],0)/2).tolist() for k in rows[0]['sources']}
        assert np.ptp([r['metrics'][0] for r in avg.values()])==0
        (R/f'{mode}.json').write_text(json.dumps(dict(avg=avg,daily=raw[mode],ci=ci),indent=2,allow_nan=False))
    print('finished')

if __name__=='__main__':
    if sys.argv[1]=='lock':
        wait_until(lambda:all(tag(a,s).with_suffix('.json').exists() for a in ARMS for s in SEEDS))
        cfg=lock()
        f=R/'lock.tmp'
        f.write_text(json.dumps(cfg,indent=2))
        f.replace(R/'lock.json')
        print({a:x['epoch'] for a,x in cfg.items()})
        wait_until(lambda:all((R/f'done_{s}').exists() for s in SEEDS))
        summarize(cfg)
    else:
        wait_until(lambda:(R/'lock.json').exists())
        infer(json.loads((R/'lock.json').read_text()),int(sys.argv[1]))
