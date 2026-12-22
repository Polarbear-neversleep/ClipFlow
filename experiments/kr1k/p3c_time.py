"""Build point-in-time elapsed seconds aligned with P3b."""
import numpy as np
from experiments.kr1k.channels import read, midnight
from experiments.kr1k.p3b import OUT, DAYS
C = OUT.parent / 'c'

def build_time(days=DAYS,data=None):
    C.mkdir(exist_ok=True)
    events,items=read() if data is None else data
    hist=events[events.long_view.eq(1)]
    tags=items.tag.fillna(-1).to_numpy()+2
    for day in days:
        t=midnight(day)
        tail=hist[hist.time_ms<t].groupby('user_id',sort=False).tail(200)
        idx=(tail.user_id.to_numpy(),tail.groupby('user_id').cumcount(ascending=False).to_numpy())
        age=np.zeros((1000,200),np.int32)
        age[idx]=1+(t-tail.time_ms.to_numpy()-1)//1000
        seq=np.load(OUT/f'h{day}.npz')['seq']
        np.testing.assert_array_equal(age>0,seq[:,:,0]>0)
        np.testing.assert_array_equal(seq[idx][:,0],tags[tail.video_id])
        assert (np.diff(age,axis=1)[age[:,1:]>0]>=0).all()
        np.save(C/f'age{day}.npy',age)
        print(day,age.max())


if __name__ == '__main__':
    build_time()
