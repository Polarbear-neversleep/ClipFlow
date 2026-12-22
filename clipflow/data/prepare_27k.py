"""Validate the official release, stream only intrinsic features and compact logs."""
import hashlib,json,sys,tarfile,time,io,gzip
from clipflow.data.stream import Pending
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
from clipflow.data.fetch_27k import MD5,SIZE
from clipflow.data.prepare_1k import SCHEMA

N=27285
MS=86400000
OFFSET=8*3600000
DAYS=np.array([int(d.strftime('%Y%m%d')) for d in pd.date_range('20220408','20220508')])
EXPECTED={f'log_standard_{interval}_27k_part{i}.csv' for interval in ('4_08_to_4_21','4_22_to_5_08') for i in (1,2)}
EXPECTED.update(['log_random_4_22_to_5_08_27k.csv','video_features_basic_27k.csv','user_features_27k.csv'])
EXPECTED.update(f'video_features_statistic_27k_part{i}.csv' for i in (1,2,3))


def digest(path,alg='sha256'):
    h=hashlib.new(alg)
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def logs(src,rand):
    cols=dict(SCHEMA)
    reader=csv.open_csv(src,read_options=csv.ReadOptions(block_size=16<<20),
        convert_options=csv.ConvertOptions(include_columns=list(cols),column_types=cols))
    for batch in reader:
        if any(x.null_count for x in batch.columns):
            raise ValueError('missing log field')
        a= {k:batch.column(k).to_numpy() for k in cols}
        if any(x.min()<0 or x.max()>1 for x in (a['is_click'],a['is_like'],a['long_view'])):
            raise ValueError('non-binary label')
        if not (a['is_rand']==rand).all():
            raise ValueError('incorrect traffic source')
        yield batch,a


def items(src):
    cols=['video_id','author_id','video_duration','tag','upload_dt']
    for df in pd.read_csv(src,usecols=cols,dtype={'tag':'string','upload_dt':'string'},chunksize=400000):
        tag=df.tag.str.split(',',n=1).str[0]
        df['tag']=pd.to_numeric(tag,errors='coerce').fillna(-1).astype('int32')
        df['upload_dt']=pd.to_numeric(df.upload_dt.str.replace('-',''),errors='coerce').fillna(0).astype('int32')
        df['video_duration']=df.video_duration.fillna(0).clip(0,3600000).astype('int32')
        df['author_id']=df.author_id.fillna(-1).astype('int32')
        df['video_id']=df.video_id.astype('int32')
        yield pa.RecordBatch.from_pandas(df,preserve_index=False),df


def build(base,stream=False):
    src=base/'KuaiRand-27K.tar.gz'
    if not stream and (src.stat().st_size!=SIZE or digest(src,'md5')!=MD5):
        raise ValueError('release checksum')
    out=base/'compact'
    out.mkdir(exist_ok=True)
    if (out/'audit.json').exists():
        raise FileExistsError('already built')
    info=dict(md5=MD5,members={},parts={})
    uid=np.zeros((2,N),bool)
    # Bitmap indexed by the official dense video id, including metadata gaps.
    videos=np.zeros(34000000,np.uint8)
    totals=[0,0]
    day_counts=np.zeros((2,len(DAYS)),np.int64)
    shifted=0
    reader=Pending(base) if stream else None
    handle=io.BufferedReader(reader,4<<20) if stream else src.open('rb')
    with handle,gzip.GzipFile(fileobj=handle) as gz,tarfile.open(fileobj=gz,mode='r:') as tar:
        for member in tar:
            name=Path(member.name).name
            if not member.isfile() or name not in EXPECTED:
                continue
            print(time.ctime(),name,member.size,flush=True)
            if name in info['members'] or member.size==0:
                raise ValueError(name)
            info['members'][name]=member.size
            if 'statistic' in name:
                continue
            f=tar.extractfile(member)
            if name.startswith('user'):
                users=pd.read_csv(f,usecols=['user_id'])
                np.testing.assert_array_equal(np.sort(users.user_id),np.arange(N))
                continue
            basic=name.startswith('video')
            rand=int('random' in name)
            p=out/(Path(name).stem+'.parquet')
            writer=None
            n=0
            for batch,a in (items(f) if basic else logs(f,rand)):
                v=np.asarray(a['video_id'])
                assert v.min()>=0 and v.max()<len(videos)
                if basic:
                    assert not (videos[v]&4).any() and len(np.unique(v))==len(v)
                    videos[v]|=4
                else:
                    u=a['user_id']
                    assert u.min()>=0 and u.max()<N
                    uid[rand,u]=True
                    videos[v]|=1<<rand
                    dates,counts=np.unique(a['date'],return_counts=True)
                    idx=np.searchsorted(DAYS,dates)
                    np.testing.assert_array_equal(DAYS[idx],dates)
                    day_counts[rand,idx]+=counts
                    local=(a['time_ms']+OFFSET)//MS
                    shifted+=int((local!=pd.Timestamp('20220408').value//(MS*10**6)+np.searchsorted(DAYS,a['date'])).sum())
                    totals[rand]+=len(v)
                if writer is None:
                    writer=pq.ParquetWriter(p,batch.schema,compression='zstd',use_dictionary=['user_id','date','tab'] if not basic else ['tag'])
                writer.write_batch(batch)
                n+=len(v)
            writer.close()
            assert pq.ParquetFile(p).metadata.num_rows==n
            info['parts'][p.name]=dict(rows=n,bytes=p.stat().st_size,sha256=digest(p))
            print(n,flush=True)
        if stream:
            reader.verify()
    assert set(info['members'])==EXPECTED and uid.all()
    assert totals==[322278385,1186059] and (day_counts[0]>0).all()
    info.update(rows=totals,users=uid.sum(1).tolist(),dates=DAYS.tolist(),daily=day_counts.tolist(),
                shifted_rows=shifted,video_masks=np.bincount(videos,minlength=8).tolist(),
                unique_videos=[int(np.count_nonzero(videos&bit)) for bit in (1,2,4)],
                missing_basic=int(np.count_nonzero((videos>0)&(videos<4))))
    print(info,flush=True)
    (out/'audit.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    build(Path(sys.argv[1]),'--stream' in sys.argv)
