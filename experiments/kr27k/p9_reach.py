"""Catalog diagnostic only, no new rank scores. One first-positive timestamp per pair."""
import json
import numpy as np
from experiments.kr27k.p9_history import Q,DAYS,MS,OFFSET,HOUR,M,member
from clipflow.retrieval.sparse import positive,ROOT
from clipflow.retrieval.popular import rank

def main():
    rows={}
    for d in DAYS:
        with np.load(Q/f'history{d}.npz') as a:
            truth=a['truth']
            v,h,ok,prior=truth%M,a['hour'],~a['repeat'],a['prior']
        with np.load(ROOT/f'rule_{d}.npz') as a:
            hot=a['fast']
        assert len(hot)==2000
        result={}
        log=[positive(day) for day in range(d-7,d+1)]
        vv=np.concatenate([z[1] for z in log])
        tt=np.concatenate([z[2] for z in log])-(d*MS-OFFSET)
        del log
        def catalog(cut):
            keep=(tt<cut)&(tt>=cut-7*MS)
            heat=np.bincount(vv[keep],weights=np.exp2((tt[keep]-cut)/(3*HOUR)),minlength=M)
            return rank(heat,20000)
        mid=catalog(0)
        np.testing.assert_array_equal(mid[:2000],hot)
        marks=np.zeros(M,np.int32)
        marks[mid]=np.arange(1,len(mid)+1)
        daily=marks[v]
        static=(daily>0)&(daily<=2000)&ok
        _,size=np.unique(truth//M,return_counts=True)
        off=np.r_[0,size.cumsum()[:-1]]
        def record(name,hit):
            result[name]=dict(hits=int(hit.sum()),macro=float((np.add.reduceat(hit.astype(int),off)/size).mean()),
                gain=int((hit&~static).sum()),lost=int((static&~hit).sum()),new=int((hit&~prior).sum()))
        for k in (2000,5000,10000,20000):
            record(str(k),(daily>0)&(daily<=k)&ok)
        rolling=static.copy()
        for hour in [6,12,18]:
            # One full hour of delay, exclude the hour immediately before refresh.
            cut=(hour-1)*HOUR
            ids=catalog(cut)[:2000]
            mask=(h>=hour)&(h<hour+6)
            rolling[mask]=member(v[mask],np.sort(ids))&ok[mask]
        record('refresh6',rolling)
        rows[d]=result
        print(d,result)
    (Q/'reach.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
