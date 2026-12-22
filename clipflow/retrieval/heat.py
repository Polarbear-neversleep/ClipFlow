"""Pure heat control from the same shortlist, excluding all prior long watches."""
import numpy as np
from clipflow.retrieval.sparse import DAYS,OUT,ROOT,positive,N
from clipflow.data.partition import FIRST

def run():
    hist=[np.empty(0,np.int32) for _ in range(N)]
    for d in range(FIRST,max(DAYS)+1):
        if d in DAYS:
            with np.load(ROOT/f'rule_{d}.npz') as f:
                fast,users,base=f['fast'],f['users'],f['pool']
            pool=np.zeros((len(users),100),np.int32)
            top=fast[:300].tolist()
            for i,u in enumerate(users):
                seen=set(hist[u].tolist())
                seen.update(base[i].tolist())
                avail=[v for v in top if v not in seen]
                if len(avail)<100:
                    avail=[v for v in fast.tolist() if v not in seen]
                pool[i]=avail[:100]
            np.save(OUT/f'heat{d}.npy',pool)
            print(d,flush=True)
        if d<max(DAYS):
            u,v,_=positive(d)
            chunks=np.split(v[np.argsort(u,kind='stable')],np.bincount(u,minlength=N).cumsum()[:-1])
            hist=[np.concatenate([a,b]) for a,b in zip(hist,chunks)]

if __name__=='__main__':
    run()
