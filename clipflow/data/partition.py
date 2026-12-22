"""27K development partitioning and identity audit. No random or sealed labels for training."""
from pathlib import Path
import json,hashlib,shutil
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

DATA=Path('data/27k')
ROOT=Path('runs/p4')
N=27285
MS=86400000
OFFSET=8*3600000
FIRST=19090
LAST=FIRST+26  # May 4
SEAL=20220506


def verify():
    info=json.loads((DATA/'audit.json').read_text())
    assert info['rows']==[322278385,1186059] and info['users']==[N,N]
    assert info['md5']=='3e3c799a24e2d23a4d2c757fbf9adf59'
    for name,meta in info['parts'].items():
        path=DATA/name
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
        assert pq.ParquetFile(path).metadata.num_rows==meta['rows']
    return info


def signature(frame):
    idx=frame['user_id'].to_numpy()
    t=frame['time_ms'].to_numpy()
    a=np.zeros((N,2),np.int64)
    np.add.at(a[:,0],idx,1)
    np.add.at(a[:,1],idx,t)
    return a


def matching_ids(small,big):
    lut={}
    for u,row in enumerate(big):
        key=tuple(row)
        lut[key]=u if key not in lut else -1
    return np.array([lut.get(tuple(row),-1) for row in small])


def video_map(small,ids):
    # Only use unambiguous pairs. Simultaneous impressions may refer to different videos.
    known=np.full(int(small.video_id.max())+1,-1,np.int32)
    remap=np.full(N,-1,np.int32)
    found=np.flatnonzero(ids>=0)
    remap[ids[found]]=found
    matched=0
    times=(small.time_ms.to_numpy()+OFFSET)//MS
    for day in range(FIRST,LAST+1):
        a=small.loc[(times==day)&(ids[small.user_id.to_numpy()]>=0),['user_id','time_ms','video_id']]
        b=pd.read_parquet(ROOT/f'{day}.parquet',columns=['user_id','time_ms','video_id'],
                          filters=[('user_id','in',ids[found].tolist())])
        b['user_id']=remap[b.user_id]
        keys=['user_id','time_ms']
        z=a.drop_duplicates(keys,keep=False).merge(b.drop_duplicates(keys,keep=False),on=keys)
        x=z.video_id_x.to_numpy()
        y=z.video_id_y.to_numpy()
        mask=known[x]>=0
        np.testing.assert_array_equal(known[x[mask]],y[mask])
        known[x]=y
        np.testing.assert_array_equal(known[x],y)
        matched+=len(x)
    assert len(np.unique(known[known>=0]))==(known>=0).sum()
    np.save(ROOT/'video_link.npy',known)
    return dict(unique_matches=matched,mapped=int((known>=0).sum()),same_id=int((known==np.arange(len(known))).sum()))


def partition():
    import resource
    info=verify()
    ROOT.mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(ROOT).free>32*2**30
    writers={}
    counts=np.zeros((N,2),np.int64)
    for name in sorted(info['parts']):
        if not name.startswith('log_standard'):
            continue
        for batch in pq.ParquetFile(DATA/name).iter_batches(batch_size=1000000):
            a=batch.filter(pc.less(batch.column('date'),SEAL))
            assert not pc.any(pc.not_equal(a.column('is_rand'),0)).as_py()
            day=(a.column('time_ms').to_numpy()+OFFSET)//MS
            idx=np.argsort(day,kind='stable')
            sorted_day=day[idx]
            a=a.take(idx)
            for d,start,n in zip(*np.unique(sorted_day,return_index=True,return_counts=True)):
                if not FIRST<=d<=LAST:
                    continue
                b=a.slice(int(start),int(n))
                if d not in writers:
                    writers[d]=pq.ParquetWriter(ROOT/f'{d}.parquet',b.schema,compression='zstd',
                                               use_dictionary=['user_id','tab','date'])
                writers[d].write_batch(b)
                counts+=signature(b)
    for wr in writers.values():
        wr.close()
    assert set(writers)==set(range(FIRST,LAST+1))
    daily=[pq.ParquetFile(ROOT/f'{d}.parquet').metadata.num_rows for d in range(FIRST,LAST+1)]
    assert sum(daily)==counts[:,0].sum()
    small=pd.read_parquet('data/events.parquet',filters=[('date','<',SEAL),('is_rand','=',0)],
                          columns=['user_id','time_ms','video_id'])
    day=(small.time_ms+OFFSET)//MS
    small=small.loc[day.between(FIRST,LAST)]
    ids=matching_ids(signature(small)[:1000],counts)
    assert np.unique(ids[ids>=0]).size==(ids>=0).sum()
    np.save(ROOT/'user_link.npy',ids)
    video=video_map(small,ids) if (ids>=0).any() else {}
    # Keep nested cohorts independent of future activity and of the recovered 1K ids.
    np.save(ROOT/'cohort.npy',np.random.default_rng(2026).permutation(N))
    result=dict(rows=daily,user_matches=int((ids>=0).sum()),same_user_id=int((ids==np.arange(1000)).sum()),
                videos=video,peak_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                partition_bytes=sum(p.stat().st_size for p in ROOT.glob('*.parquet')))
    print(result,flush=True)
    (ROOT/'partition.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    partition()
