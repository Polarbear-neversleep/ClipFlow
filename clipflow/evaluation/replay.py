"""Matched development ablations and final six-hour evaluation."""
import json
import sys
import time
import numpy as np
from clipflow.evaluation.intraday import (P,Q,R,N,M,OUT,HOURS,HOLD,SEEDS,member,take,budget,
                      columns,blend,rerank,metrics)
from clipflow.reranking.mmr import CACHE,diversity,rerank as greedy

DEST=P/'p15'
TEST=[19118,19119,19120]
NAMES=['static','coarse','fine','blend','final']
FIELDS='r100 r10 n10 top1 ild coverage repeat hits fresh hits100'.split()


def bounded(scores,tags):
    if scores.shape[1]<10 or np.any(np.diff(scores,axis=1)>0):
        raise ValueError('expected sorted scores')
    width=int((scores>=scores[:,9:10]-.05).sum(1).max())
    values=scores[:,:width]
    labels=tags[:,:width]
    return greedy(values,None,labels,None,0,.05,0)


def matched(day,seed,author,tag,verify):
    with np.load(OUT/f'labels{day}.npz') as labels:
        target,period=labels['truth'],labels['period']
    with np.load(P/'p12'/f'{day}_{seed}.npz') as cache:
        users=cache['user'].astype('int64')
        fine=cache['fine']
    with np.load(Q/f'dcn_{seed}_{day}.npz') as data:
        index=data['idx']
    with np.load(R/f'{day}_{seed}.npz') as data:
        pool=data['pool']
    ids=take(pool,index)
    coarse=take(np.load(R/f'dcn_{seed}_{day}.npy'),index)
    length=(pool>=0).sum(1)
    with np.load(P/f'{day}_{seed}.npz') as base:
        np.testing.assert_array_equal(users,base['u'])
        history=base['h'][:,:,0]
    preferences=np.zeros((len(users),128),'f')
    row,col=np.where(history>=2)
    np.add.at(preferences,(row,history[row,col]-2),1)
    preferences/=preferences.sum(1,keepdims=True).clip(1)
    alpha=blend(fine,coarse)
    for hour in HOURS:
        truth=target[period==hour]
        count=np.bincount(truth//M,minlength=N)[users]
        keep=count>0
        assert count.sum()==len(truth)
        active=users[keep]
        size=count[keep]
        candidate,first,second=ids,coarse,fine
        if hour:
            with np.load(OUT/f'extra{day}_{hour}_{seed}.npz') as extra:
                cols=columns('fresh',20)
                candidate=np.column_stack([ids,extra['ids'][:,cols]])
                first=np.column_stack([coarse,np.where(budget(length,20),extra['coarse'][:,cols],-np.inf)])
                second=np.column_stack([fine,extra['fine'][:,cols]])
        chosen,order=rerank(first[keep],second[keep])
        video=take(candidate[keep],chosen)
        assert (np.diff(np.sort(video,axis=1),axis=1)>0).all()
        raw=take(first[keep],chosen)
        deep=take(second[keep],chosen)
        scores=take(blend(deep,raw),order)
        topics=tag[take(video,order)]
        start=time.perf_counter()
        reference=greedy(scores,None,topics,None,0,.05,0)
        split=time.perf_counter()
        fast=bounded(scores,topics)
        end=time.perf_counter()
        np.testing.assert_array_equal(fast,reference)
        if verify:
            with np.load(CACHE/f'{day}_{seed}_{hour}.npz') as ref:
                np.testing.assert_array_equal(take(video,order),ref['ids'])
                np.testing.assert_array_equal(scores,ref['scores'])
        labels=member(active[:,None]*M+video,truth)
        frozen=member(active[:,None]*M+ids[keep],truth)
        arms={'static':np.argsort(-alpha[keep],kind='stable')[:,:10],
              'coarse':np.argsort(-raw,kind='stable')[:,:10],
              'fine':np.argsort(-deep,kind='stable')[:,:10],
              'blend':order[:,:10],'final':take(order,fast)}
        results=[]
        for name,top in arms.items():
            static=name=='static'
            hits=frozen if static else labels
            listed=take(ids[keep] if static else video,top)
            rel=take(hits,top)
            fresh=np.zeros(len(active)) if static else (rel&(take(chosen,top)>=100)).sum(1)
            repeat,_,_,ild,coverage,_=diversity(author[listed],tag[listed],preferences[keep])
            results.append(np.column_stack([metrics(hits,size,top),rel[:,0],ild,coverage,repeat,
                                            rel.sum(1),fresh,hits.sum(1)]))
        yield hour,active,np.stack(results,1),len(truth),[split-start,end-split]


def run(days,dev):
    DEST.mkdir(exist_ok=True)
    result={}
    author,tag=[np.load(CACHE/f'{key}.npy',mmap_mode='r') for key in ('author_id','tag')]
    summed=np.zeros((N,len(NAMES),len(FIELDS)))
    counts=np.zeros(N)
    timing=np.zeros(2)
    for day in days:
        for seed in SEEDS:
            for hour,users,values,positives,times in matched(day,seed,author,tag,dev):
                key=f'{day}_{seed}_{hour}'
                counts[users]+=1
                summed[users]+=values
                timing+=times
                result[key]=dict(n=len(users),positives=positives,means=values.mean(0).tolist())
            print('checked',day,seed)
    total=summed.sum(0)
    average=total/counts.sum()
    average[:,7:]=total[:,7:]/len(SEEDS)
    summary={name:dict(zip(FIELDS,row)) for name,row in zip(NAMES,average)}
    if dev:
        ref=json.loads((CACHE/'replay.json').read_text())['summary']['mmr0.05']
        for key in ('r100','r10','n10','ild','coverage','hits','fresh'):
            np.testing.assert_allclose(summary['final'][key],ref[key],atol=1e-10)
    rng=np.random.default_rng(20261218)
    draws=[]
    for _ in range(20):
        weights=rng.poisson(1.,(100,N)).astype(float)
        draws.append((weights@summed.reshape(N,-1)/(weights@counts)[:,None]).reshape(100,len(NAMES),-1))
    samples=np.concatenate(draws)
    intervals={}
    for left,right in [(4,0),(4,3),(3,0),(3,1),(3,2)]:
        limits=np.quantile(samples[:,left]-samples[:,right],[.025,.975],axis=0)
        intervals[NAMES[left]+'-'+NAMES[right]]=dict(zip(FIELDS,limits.T.tolist()))
    report=dict(summary=summary,fields=FIELDS,arms=NAMES,windows=result,ci=intervals,
                requests=counts.sum()/2,unique_users=int((counts>0).sum()),mmr_seconds=timing.tolist())
    path=DEST/('development.json' if dev else 'final.json')
    with path.open('x') as file:json.dump(report,file,indent=2,allow_nan=False)
    print(summary,timing)


if __name__=='__main__':
    run(HOLD,True)
