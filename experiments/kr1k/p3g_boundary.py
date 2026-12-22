"""Measure rank stranding and observable alternatives without retraining."""
import json
import numpy as np
from experiments.kr1k.p3e import ROOT, WINDOWS, SEEDS, OUT

def diagnose(w):
    result={}
    for s in SEEDS:
        with np.load(OUT/f'{w}_{s}_long_transfer.npz') as f:
            users,pred=f['users'],f['scores']
        off=0
        for d in WINDOWS[w]:
            with np.load(ROOT/f'day_{d}_{s}.npz') as f:
                u,y,new,pool=f['users'],f['y'][:,:,0]>0,f['new'],f['pool']
            end=off+len(u)
            np.testing.assert_array_equal(u,users[off:end])
            order=np.argsort(-pred[off:end],axis=1,kind='stable')
            lab,extra,score=[np.take_along_axis(v,order,1) for v in (y,new,pred[off:end])]
            off=end
            gap=score[:,9:10]-score
            cuts=[0,10,15,30,50,100]
            bins=lambda v:[int(v[:,a:b].sum()) for a,b in zip(cuts,cuts[1:])]
            result.setdefault(d,{})[s]=dict(positive=bins(lab),added=bins(lab&extra),
                candidates=bins(extra),queries=len(u),
                miss11=int((~lab[:,9]&lab[:,10]).sum()),
                miss15=int((~lab[:,9]&lab[:,10:15].any(1)).sum()),
                near15=int(((gap[:,10:15]<=.1)&lab[:,10:15]).sum()),
                ties=int((gap[:,10]==0).sum()),
                lost30=int((~lab[:,:10].any(1)&lab[:,10:30].any(1)).sum()))
        assert off==len(users)
    summary={k:(np.sum([a[k] for day in result.values() for a in day.values()],axis=0)/len(SEEDS)).tolist()
             for k in result[WINDOWS[w][0]][SEEDS[0]]}
    print(w,summary)
    return dict(summary=summary,daily=result)

if __name__=='__main__':
    (ROOT.parent/'p3g_boundary.json').write_text(json.dumps({w:diagnose(w) for w in WINDOWS},indent=2))
