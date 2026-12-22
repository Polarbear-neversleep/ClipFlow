import numpy as np
import pandas as pd
import json
from clipflow.ranking.fine.lightweight import R,TR,P,SEEDS,tag,digest,p
from clipflow.data.slates import ROOT,M,MS,OFFSET,contains

def main():
    output={}
    for d in TR:
        frame=pd.read_parquet(ROOT/f'{d}.parquet',columns=['user_id','video_id','time_ms','is_rand','is_like'])
        u,v,t,r,y=[frame[c].to_numpy() for c in frame]
        assert ((t+OFFSET)//MS==d).all() and not r.any() and ((y==0)|(y==1)).all()
        liked=np.unique(u[y==1].astype(np.int64)*M+v[y==1])
        for s in SEEDS:
            a=p.load(d,s)
            path=P/'revive'/f'label{d}_{s}.npy'
            truth=contains(a['u'].astype(np.int64)[:,None]*M+a['pool'],liked)
            np.testing.assert_array_equal(truth,np.load(path)[:,:,1])
            keep=a['y'].any(1)
            output[f'{d}_{s}']=dict(likes=int(truth.sum()),kept=int(truth[keep].sum()),
                overlap=int((a['y']&truth).sum()),lists=int(keep.sum()),with_like=int(truth[keep].any(1).sum()),hash=digest(path))
        print(d)
    (R/'audit.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':main()
