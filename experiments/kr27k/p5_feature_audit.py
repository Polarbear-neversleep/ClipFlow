"""Inspect training inputs and gain concentration, without using holdout targets."""
import json
import numpy as np
import lightgbm as lgb
from clipflow.ranking.fine.baseline import P,TRAIN,SEEDS,FIELDS,load

def audit(seed):
    names=FIELDS+['tag','duration']
    model=lgb.Booster(model_file=str(P/f'tree_{seed}.txt'))
    gain=model.feature_importance(importance_type='gain')
    assert len(gain)==len(names)
    bounds=[]
    for d in TRAIN:
        a=load(d,seed)
        x=a['x']
        assert (x[:,:,0]==np.arange(1,101)).all()
        assert np.allclose(x[:,:,0]*x[:,:,1],1.)
        assert np.array_equal(a['h'][:,:,0]>0,a['age']>0)
        assert (x[:,:,4]<=x[:,:,3]).all() and (x[:,:,5]<=x[:,:,4]).all()
        assert (x[:,:,19]<=x[:,:,18]).all()
        assert (x[:,:,14]==(a['route']>=3)).all()
        assert ((x[:,:,8]>0)|((x[:,:,9]==0)&(x[:,:,10]==0))).all()
        z=np.concatenate([x,a['i']],-1)
        bounds.append([z.min((0,1)),z.max((0,1))])
    low,high=np.min(bounds,0)[0],np.max(bounds,0)[1]
    report=dict(zip(names,np.column_stack([low,high,gain/gain.sum()]).tolist()))
    print(seed,sorted(report.items(),key=lambda x:-x[1][2])[:6])
    return report

if __name__=='__main__':
    rows={s:audit(s) for s in SEEDS}
    (P/'feature_check.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
