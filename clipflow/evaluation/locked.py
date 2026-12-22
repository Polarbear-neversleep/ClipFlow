"""One locked replay. No parameter updates after May 5."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from clipflow.evaluation.replay import DEST,TEST,NAMES,P,SEEDS,R,Q,OUT,run,take
from clipflow.data.partition import DATA,ROOT,MS,OFFSET,SEAL
from clipflow.data.slates import Builder,load_lock,LOCK,replay
from clipflow.evaluation.audit import HASH,P7,digest
from clipflow.ranking.coarse.screen import select
from clipflow.inference.cache import Fast

LOCKFILE=DEST/'protocol.json'


def save(path,value):
    with path.open('x') as file:
        json.dump(value,file,indent=2,allow_nan=False)


def protocol():
    assert TEST==list(range(19118,19121)) and SEAL==20220506
    assert (DEST/'development.json').exists() and (DEST/'bench.json').exists()
    assert json.loads((OUT/'select.json').read_text())['winner']=='fresh20'
    assert json.loads((P/'p14/select.json').read_text())['winner']=='mmr0.05'
    gate=load_lock(LOCK)
    weights=json.loads((R/'dcn_lock.json').read_text())
    assert weights['step']==3
    for index,seed in enumerate(SEEDS):
        assert digest(P7/f'lite200_{seed}_1.pt')==HASH[index]
        assert digest(R/f'dcn_{seed}_3.model')==weights['hashes'][index]
    return dict(days=TEST,seeds=list(SEEDS),arms=NAMES,primary='final',reference='static',
                tower_training=[19115,19116,19117],gate=gate['winner'],gate_hash=LOCK,
                rank=HASH,dcn=weights['hashes'],fresh=20,lag_hours=1,blend=.5,mmr=.05,
                timezone='Asia/Shanghai',source='standard',timestamp='first daily long_view',
                code={path.as_posix():digest(path) for folder in ('clipflow','experiments') for path in sorted(Path(folder).rglob('*.py'))})


def partition():
    import pyarrow.parquet as pq
    from clipflow.data.partition import verify
    info=verify()
    inputs=[DATA/name for name in sorted(info['parts']) if name.startswith('log_standard_4_22')]
    assert len(inputs)==2
    writers={}
    audit={}
    for path in inputs:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=500000,columns=['user_id','video_id','time_ms','date','long_view','is_rand']):
            stamp=batch.column('time_ms').to_numpy()
            dates=batch.column('date').to_numpy()
            local=(stamp+OFFSET)//MS
            for day in [TEST[0]-1]+TEST:
                chosen=(local==day)
                if day<TEST[0]:chosen&=dates<SEAL
                if not chosen.any():continue
                subset=batch.filter(chosen)
                assert (subset.column('is_rand').to_numpy()==0).all()
                if day not in writers:
                    dest=ROOT/f'{day}.parquet'
                    assert not dest.exists()
                    writers[day]=pq.ParquetWriter(DEST/dest.name,subset.schema,compression='zstd')
                    audit[day]=np.zeros(24,dtype='int64')
                writers[day].write_batch(subset)
                audit[day]+=np.bincount(((stamp[chosen]+OFFSET)%MS)//3600000,minlength=24)
    for writer in writers.values():writer.close()
    assert set(writers)==set([19117]+TEST)
    for day in writers:
        (DEST/f'{day}.parquet').rename(ROOT/f'{day}.parquet')
    save(DEST/'hours.json',{str(day):hours.tolist() for day,hours in audit.items()})
    print('partition ready',time.ctime())


def tower_file(day,seed):
    assert day in TEST
    return DEST/f'{TEST[0]}_{seed}.pt'


def frozen_towers():
    import experiments.kr27k.p4d_data as p4d_data
    p4d_data.NEW=TEST[:1]
    p4d_data.DIR=DEST
    for seed in SEEDS:p4d_data.towers(seed)
    hashes=[digest(tower_file(TEST[0],seed)) for seed in SEEDS]
    if not (DEST/'towers.json').exists():save(DEST/'towers.json',hashes)
    assert hashes==json.loads((DEST/'towers.json').read_text())


def loader(day,seed):
    assert day in TEST and seed in SEEDS
    stamp=json.loads((DEST/f'sample{day}_{seed}.json').read_text())
    path=P/f'{day}_{seed}.npz'
    assert stamp['sha256']==digest(path) and stamp['checkpoint']==digest(tower_file(day,seed))
    with np.load(path) as file:return dict(file)


def candidates():
    import clipflow.ranking.coarse.candidates as p10_data
    builder=Builder()
    config=load_lock(LOCK)
    with torch.inference_mode():
        for slate in replay(TEST,tower_file,builder.prepare):
            day,seed=slate.day,slate.seed
            path=DEST/f'sample{day}_{seed}.json'
            if not path.exists():
                record=builder.build(slate,config,forward=True,tower_path=tower_file)
                save(path,record)
            p10_data.build(slate,builder,config,forward=loader)
    print('candidates ready',time.ctime())


@torch.inference_mode()
def rank(seed):
    from clipflow.ranking.coarse.dcnv2 import DCN
    from experiments.kr27k.p11_eval import params,arrays,prepare
    import clipflow.retrieval.refresh as p13_scores
    model,mean,scale=params('dcn',seed,'frozen')
    fast=Fast(model)
    state,center,spread=torch.load(R/f'dcn_{seed}_3.model',weights_only=True,map_location='cpu')
    network=DCN(30)
    network.load_state_dict(state)
    network.cuda().eval()
    for day in TEST:
        data=loader(day,seed)
        with np.load(R/f'{day}_{seed}.npz') as file:
            valid=file['pool']>=0
            features=file['x']
            raw=np.concatenate([features,file['r']],2)
            raw[:,100:,0]=101
            raw[:,100:,1]=0
            coarse=np.full(valid.shape,-np.inf,'f')
            blocks=torch.from_numpy(raw[valid]).split(65536)
            coarse[valid]=torch.cat([network(((batch-center)/spread).clamp(-6,6).cuda()) for batch in blocks]).cpu().numpy()
            assert np.isfinite(coarse[valid]).all()
            index=select(coarse,0)
            assert take(valid,index).all()
            data.update(x=take(features,index),i=take(file['i'],index),y=take(file['y'],index))
        batch=prepare(arrays(data,mean,scale),'frozen')
        fine=torch.cat([fast(*(tensor[start:start+128].cuda() for tensor in batch[:-1]))
                        for start in range(0,len(index),128)]).cpu().numpy()
        assert np.isfinite(fine).all()
        np.save(R/f'dcn_{seed}_{day}.npy',coarse)
        np.savez(Q/f'dcn_{seed}_{day}.npz',idx=index)
        np.savez(P/'p12'/f'{day}_{seed}.npz',user=data['u'],fine=fine)
        print('ranked',day,seed,time.ctime())
    p13_scores.run(seed,TEST,loader,tower_file)


def main(stage):
    assert not (DEST/'final.json').exists()
    if stage=='lock':
        save(LOCKFILE,protocol())
        return
    assert json.loads(LOCKFILE.read_text())==protocol()
    if stage=='partition':partition()
    elif stage=='towers':frozen_towers()
    elif stage=='catalog':
        from clipflow.retrieval.intraday import build
        build(TEST)
    elif stage=='rules':
        import experiments.kr27k.p4d_data as p4d_data
        p4d_data.NEW=TEST
        p4d_data.rules()
    elif stage=='sparse':
        import clipflow.retrieval.sparse as p4_sparse
        p4_sparse.DAYS=TEST
        p4_sparse.main()
    elif stage=='pool':candidates()
    elif stage in ('42','2026'):rank(int(stage))
    elif stage=='report':run(TEST,False)
    else:raise ValueError(stage)


if __name__=='__main__':main(sys.argv[1])
