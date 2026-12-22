"""Check structural ablations at the same checkpoint as HyFormer slow50."""
import json,sys
import numpy as np
import torch
from clipflow.ranking.fine.selection import OUT,SEEDS,STRUCT,HOLD,setup,p,make,digest,arrays,adapt,predict
from experiments.kr27k.p5r_eval import attribution,measure,intervals

def main():
    from experiments.kr27k.p6_eval import wait_until
    wait_until(lambda:all((OUT/f'complete_{s}').exists() for s in SEEDS))
    setup()
    cfg=json.loads((OUT/'lock.json').read_text())
    ep=cfg['arms']['hy_slow50']['epoch']-1
    names=['hy_slow50']+['hy_'+a for a in STRUCT if a!='no_decode']
    active=np.zeros((p.N,8))
    panel={name:np.zeros((p.N,8,2)) for name in names}
    daily={}
    for j,(s,d) in enumerate((s,d) for s in SEEDS for d in HOLD):
        v=p.load(d,s)
        u=v['u']
        active[u,j]=1
        route=attribution(v,d)
        row=daily[f'{d}_{s}']={}
        for name in names:
            if cfg['arms'][name]['epoch']==ep+1:
                z=np.load(OUT/f'pred_{name}_{s}_{d}.npy')
            else:
                a=name[3:]
                model=make('hy',a)
                ck=OUT/f'{name}_{s}_{ep}.pt'
                assert digest(ck)==json.loads((OUT/f'{name}_{s}.json').read_text())['hashes'][ep]
                state,mu,sd=torch.load(ck,weights_only=True,map_location='cpu')
                model.load_state_dict(state)
                z=predict(model,adapt(arrays(v,mu.numpy(),sd.numpy()),'hy',a))
            m,row[name]=measure(z,v,route)
            panel[name][u,j]=m[:,1:]
        print(d,s)
    avg={name:np.mean([r[name]['metrics'] for r in daily.values()],0).tolist() for name in names}
    ci=intervals(panel,active,{'hy_slow50'})
    (OUT/'fixed.json').write_text(json.dumps(dict(epoch=ep+1,avg=avg,daily=daily,ci=ci),indent=2))
    print(avg)

if __name__=='__main__':main()
