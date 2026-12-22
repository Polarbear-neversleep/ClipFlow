"""Align retained feedback by source row. Never merge separate views of one video."""
import numpy as np
from experiments.kr1k.p3h_data import read,midnight,OUT as OLD,ROOT,STREAMS,WINDOWS

OUT=ROOT/'j'


def merge_rows(ids,seq):
    # Global row ids increase chronologically, including the existing tie breaker.
    n,m=ids.shape
    bits=np.repeat([1,2,4],[k for _,k in STREAMS])
    order=np.argsort(-ids,axis=1,kind='stable')
    rows=np.take_along_axis(ids,order,1)
    start=(rows>0)&(rows!=np.roll(rows,1,axis=1))
    start[:,0]=rows[:,0]>0
    slot=start.cumsum(1)-1
    u,j=np.nonzero(rows)
    src=order[u,j]
    dst=(u,slot[u,j])
    merged=np.zeros((n,m,4),np.int32)
    merged[dst[0],dst[1],:3]=seq[u,src]
    np.testing.assert_array_equal(merged[dst[0],dst[1],:3],seq[u,src])
    np.bitwise_or.at(merged[:,:,3],dst,bits[src].astype(np.int32))
    aligned=np.zeros_like(ids,dtype=np.int32)
    aligned[u,src]=merged[dst[0],dst[1],3]
    for bit in (1,2,4):
        np.testing.assert_array_equal(((merged[:,:,3]&bit)>0).sum(1),(ids[:,bits==bit]>0).sum(1))
    return merged,aligned[:,:200]


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    events=read()[0].reset_index(drop=True)
    assert events.time_ms.is_monotonic_increasing
    for day in list(range(20220412,20220431))+WINDOWS['may']:
        cutoff=midnight(day)
        seq=np.load(OLD/f'seq{day}.npy')
        ids=np.zeros(seq.shape[:2],np.int64)
        off=0
        for field,length in STREAMS:
            selected=events[(events.time_ms<cutoff)&events[field].eq(1)].groupby('user_id',sort=False).tail(length)
            ix=selected.user_id.to_numpy(),off+selected.groupby('user_id').cumcount(ascending=False).to_numpy()
            ids[ix]=selected.index.to_numpy()+1
            np.testing.assert_array_equal(seq[:,:,2][ix],1+(cutoff-selected.time_ms.to_numpy()-1)//1000)
            off+=length
        np.testing.assert_array_equal(ids>0,seq[:,:,2]>0)
        merged,aligned=merge_rows(ids,seq)
        np.testing.assert_array_equal(aligned>0,seq[:,:200,2]>0)
        np.savez(OUT/f'events{day}.npz',merged=merged,aligned=aligned)
        print(day,np.bincount(merged[:,:,3].ravel()),flush=True)
