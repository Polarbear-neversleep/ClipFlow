"""Strict as-of behavior histories aligned to the frozen query packs."""
import numpy as np
from experiments.kr1k.channels import read,midnight
from experiments.kr1k.p3c import C,ROOT,WINDOWS
from experiments.kr1k.p3b import OUT as OLD

OUT=ROOT/'h'
STREAMS=[('long_view',200),('is_click',100),('is_like',20)]


def build():
    OUT.mkdir(exist_ok=True)
    events,items=read()
    tag=items.tag.fillna(-1).to_numpy()+2
    bucket=np.digitize(items.video_duration.fillna(0),[1,5000,10000,20000,30000,60000,120000])+1
    assert events.time_ms.is_monotonic_increasing
    for d in list(range(20220412,20220431))+WINDOWS['may']:
        t=midnight(d)
        arrays=[]
        for field,n in STREAMS:
            rows=events.loc[(events.time_ms<t)&events[field].eq(1)].groupby('user_id',sort=False).tail(n)
            idx=(rows.user_id.to_numpy(),rows.groupby('user_id').cumcount(ascending=False).to_numpy())
            a=np.zeros((1000,n,3),np.int32)
            a[idx]=np.stack([tag[rows.video_id],bucket[rows.video_id],1+(t-rows.time_ms.to_numpy()-1)//1000],1)
            assert (a[idx][:,2]>0).all()
            assert (np.diff(a[:,:,2],axis=1)[a[:,1:,2]>0]>=0).all()
            arrays.append(a)
        np.testing.assert_array_equal(arrays[0][:,:,:2],np.load(OLD/f'h{d}.npz')['seq'])
        np.testing.assert_array_equal(arrays[0][:,:,2],np.load(C/f'age{d}.npy'))
        np.save(OUT/f'seq{d}.npy',np.concatenate(arrays,1))
        print(d,[(int((x[:,:,0]>0).sum()),int((x[:,0,0]>0).sum())) for x in arrays],flush=True)

if __name__=='__main__':
    build()
