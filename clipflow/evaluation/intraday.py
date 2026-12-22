"""Window-matched rolling proposals compete against cached midnight candidates."""
import json
import sys
import numpy as np
from clipflow.retrieval.intraday import OUT, HOURS, M, P, VA, HOLD
from clipflow.ranking.fine.baseline import metrics, N, SEEDS
from experiments.kr27k.p9_history import member
from clipflow.ranking.coarse.screen import take
from experiments.kr27k.p11_oof import Q,R
from experiments.kr27k.p11_eval import blend

ARMS=['static']+[name+str(count) for name in ('hot','fresh','rising','mixed') for count in (5,20)]


def columns(name,count):
    if name=='mixed':
        return np.ravel(np.column_stack([np.arange(20,40),np.arange(40,60)]))[:count]
    start={'hot':0,'fresh':20,'rising':40}[name]
    return np.arange(start,start+count)


def rerank(coarse,fine):
    index=np.sort(np.argsort(-coarse,kind='stable')[:,:100],1)
    score=blend(take(fine,index),take(coarse,index))
    order=np.argsort(-score,kind='stable')
    return index,order


def budget(length,count):
    assert (length>=100).all()
    return np.arange(count)[None,:] < length[:,None]-100


def evaluate(day,seed):
    assert day in VA+HOLD and seed in SEEDS
    with np.load(OUT/f'labels{day}.npz') as labels:
        truth,period,new=labels['truth'],labels['period'],labels['new']
    with np.load(P/'p12'/f'{day}_{seed}.npz') as cache:
        users=cache['user'].astype('int64')
        fine=cache['fine']
        old=cache['truth']
    with np.load(Q/f'dcn_{seed}_{day}.npz') as data:
        index=data['idx']
    with np.load(R/f'{day}_{seed}.npz') as data:
        ids=take(data['pool'],index)
        length=(data['pool']>=0).sum(1)
    assert length.min()>=100
    if day in VA:
        from clipflow.ranking.coarse.dcnv2 import predict
        values=[]
        predict('dcn',seed,[day],[3],save=lambda date,scores:values.append(take(scores,index)))
        coarse=values[0]
    else:
        coarse=take(np.load(R/f'dcn_{seed}_{day}.npy'),index)
    key=users[:,None]*M+ids
    np.testing.assert_array_equal(member(key,truth),old)
    results={}
    for hour in HOURS:
        target=truth[period==hour]
        first=truth[(period==hour)&new]
        size=np.bincount(target//M,minlength=N)[users]
        active=size>0
        assert size.sum()==len(target)
        original=member(key,target)
        if hour:
            with np.load(OUT/f'extra{day}_{hour}_{seed}.npz') as data:
                extra=dict(data)
            extra_key=users[:,None]*M+extra['ids']
            extra_y=member(extra_key,target)
            extra_new=member(extra_key,first)
        window={}
        for arm in ARMS:
            if not hour and arm!='static':
                window[arm]=window['static']
                continue
            if arm=='static':
                selected,order=rerank(coarse,fine)
                hits=original
                entrant=np.zeros_like(hits)
                new_hit=entrant
                proposed=0
            else:
                name=arm.rstrip('0123456789')
                cols=columns(name,int(arm[len(name):]))
                allowed=budget(length,len(cols))
                selected,order=rerank(np.column_stack([coarse,np.where(allowed,extra['coarse'][:,cols],-np.inf)]),
                                      np.column_stack([fine,extra['fine'][:,cols]]))
                hits=take(np.column_stack([original,extra_y[:,cols]]),selected)
                entrant=selected>=100
                new_hit=take(np.column_stack([np.zeros_like(original),extra_new[:,cols]]),selected)
                proposed=int((extra_y[:,cols]&allowed).sum())
            mat=metrics(hits[active],size[active],order[active])
            top=np.zeros_like(hits)
            np.put_along_axis(top,order[:,:10],True,1)
            top &= hits
            if arm=='static':
                reference=top
                assert not member(key[original],first).any()
            retained=np.zeros_like(hits)
            row,col=np.where(top&~entrant)
            retained[row,selected[row,col]]=True
            window[arm]=dict(n=int(active.sum()),positives=len(target),new_labels=len(first),
                mean=mat.mean(0).tolist(),proposed=proposed,
                admitted=int(entrant[active].sum()),hits=int(hits.sum()),top=int(top.sum()),
                extra100=int((hits&entrant).sum()),new100=int(new_hit.sum()),
                extra10=int((top&entrant).sum()),new10=int((top&new_hit).sum()),
                gained=int((retained&~reference).sum()+(top&entrant).sum()),
                lost=int((reference&~retained).sum()))
            assert window[arm]['top']==window['static']['top']+window[arm]['gained']-window[arm]['lost']
        results[str(hour)]=window
    return results


def aggregate(rows,arm,hours=HOURS):
    values=[day[str(hour)][arm] for day in rows for hour in hours]
    result={key:sum(row[key] for row in values)/len(SEEDS) for key in values[0] if key!='mean'}
    result['mean']=np.average([row['mean'] for row in values],weights=[row['n'] for row in values],axis=0).tolist()
    return result


def run(stage):
    assert stage in ('select','replay')
    path=OUT/'select.json'
    if stage=='replay':
        winner=json.loads(path.read_text())['winner']
    days=VA if stage=='select' else HOLD
    rows={}
    for day in days:
        for seed in SEEDS:
            file=OUT/f'window{day}_{seed}.json'
            if not file.exists():
                result=evaluate(day,seed)
                file.write_text(json.dumps(result,allow_nan=False))
            rows[f'{day}_{seed}']=json.loads(file.read_text())
            print(day,seed)
    summary={arm:aggregate(rows.values(),arm) for arm in ARMS}
    if stage=='select':
        def utility(arm):
            recall,ndcg=summary[arm]['mean'][1:]
            return recall/.01+ndcg/.05
        winner=max(ARMS[1:],key=utility)
    for arm,row in summary.items():
        print(arm,row['mean'],row['top'],row['extra10'],row['new10'])
    print('winner',winner)
    result=dict(winner=winner,summary=summary,
                by_hour={hour:{arm:aggregate(rows.values(),arm,[hour]) for arm in ARMS} for hour in HOURS},
                daily=rows)
    dest=OUT/f'{stage}.json'
    if dest.exists():assert json.loads(dest.read_text())==result
    else:dest.write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':run(sys.argv[1])
