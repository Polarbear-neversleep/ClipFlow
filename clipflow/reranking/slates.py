"""Rebuild P13 fresh20 lists without training or touching sealed days."""
import json
import sys
import numpy as np
import pandas as pd
from clipflow.evaluation.intraday import (VA,HOLD,SEEDS,OUT,HOURS,P,Q,R,N,M,member,metrics,take,
                      budget,columns,rerank,blend)
from clipflow.data.partition import DATA

CACHE=P/'p14'


def prepare(day,seed):
    assert day in VA+HOLD and seed in SEEDS
    with np.load(OUT/f'labels{day}.npz') as labels:
        truth,period=labels['truth'],labels['period']
    with np.load(P/'p12'/f'{day}_{seed}.npz') as frozen:
        users=frozen['user'].astype('int64')
        fine=frozen['fine']
    with np.load(Q/f'dcn_{seed}_{day}.npz') as data:
        index=data['idx']
    with np.load(R/f'{day}_{seed}.npz') as data:
        pool=data['pool']
        ids=take(pool,index)
        length=(pool>=0).sum(1)
    if day in VA:
        from clipflow.ranking.coarse.dcnv2 import predict
        values=[]
        predict('dcn',seed,[day],[3],save=lambda date,scores:values.append(take(scores,index)))
        coarse=values[0]
    else:
        coarse=take(np.load(R/f'dcn_{seed}_{day}.npy'),index)
    reference=json.loads((OUT/f'window{day}_{seed}.json').read_text())
    for hour in HOURS:
        target=truth[period==hour]
        size=np.bincount(target//M,minlength=N)[users]
        active=size>0
        candidates,stage,final=ids,coarse,fine
        if hour:
            with np.load(OUT/f'extra{day}_{hour}_{seed}.npz') as extra:
                cols=columns('fresh',20)
                candidates=np.column_stack([ids,extra['ids'][:,cols]])
                stage=np.column_stack([coarse,np.where(budget(length,20),extra['coarse'][:,cols],-np.inf)])
                final=np.column_stack([fine,extra['fine'][:,cols]])
        chosen,order=rerank(stage,final)
        scores=blend(take(final,chosen),take(stage,chosen))
        sorted_index=take(chosen,order)[active]
        videos=take(candidates[active],sorted_index)
        assert (np.diff(np.sort(videos,axis=1),axis=1)>0).all()
        hits=member(users[active,None]*M+videos,target)
        baseline=metrics(hits,size[active],np.broadcast_to(np.arange(10),hits.shape[:1]+(10,)))
        ref=reference[str(hour)]['fresh20']
        np.testing.assert_allclose(baseline.mean(0),ref['mean'],atol=1e-12)
        assert int(hits[:,:10].sum())==ref['top']
        assert int((hits[:,:10]&(sorted_index[:,:10]>=100)).sum())==ref['new10']
        np.savez(CACHE/f'{day}_{seed}_{hour}.npz',user=users[active],ids=videos,
                 scores=take(scores,order)[active],new=sorted_index>=100,
                 size=size[active],hits=hits)
    print('verified',day,seed)


def metadata():
    info=pd.read_parquet(DATA/'video_features_basic_27k.parquet',columns=['video_id','author_id','tag'])
    print(info.agg(['min','max','count']))
    assert info.video_id.is_unique
    for key in ('author_id','tag'):
        values=np.full(M,-1,np.int64)
        values[info.video_id.to_numpy()]=info[key].fillna(-1).to_numpy()
        np.save(CACHE/f'{key}.npy',values)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    seed=int(sys.argv[1])
    if seed==SEEDS[0]:metadata()
    for day in VA+HOLD:prepare(day,seed)
