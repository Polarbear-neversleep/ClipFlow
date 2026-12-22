"""Identify duplicate exposure rows without conflating independent views."""
import json
import numpy as np
from experiments.kr1k.p3h_data import read, midnight, STREAMS, OUT as OLD, ROOT, WINDOWS
from experiments.kr1k.p3e import SEEDS,metrics
OUT=ROOT/'i'


def masks(ids,vid,age):
    # Precedence long > like > click for duplicates. Compare only retained tails.
    flags=np.zeros((*ids.shape,3),bool)
    for u in range(len(ids)):
        for a,b,ref in [(300,320,slice(0,200)),(200,300,np.r_[0:200,300:320])]:
            valid=ids[u,a:b]>0
            for col,z in enumerate((ids,vid)):
                flags[u,a:b,col]=valid & np.isin(z[u,a:b],z[u,ref])
            horizon=age[u,:200].max()
            flags[u,a:b,2]=valid & (horizon>0) & (age[u,a:b]>horizon)
    return flags


def audit(w):
    profiles=[]
    delta=[]
    for day in WINDOWS[w]:
        seq=np.load(OLD/f'seq{day}.npy')
        flags=np.load(OUT/f'flags{day}.npy')
        with np.load(ROOT/f'day_{day}_42.npz') as f:
            users=f['users']
        age=seq[users,:,2]
        pieces=[]
        for start,end in [(0,200),(200,300),(300,320)]:
            z=age[:,start:end]
            pieces.append(np.column_stack([(z>0).sum(1),z.max(1)/86400,flags[users,start:end].sum(1)]))
        profiles.append(np.stack(pieces,1))
    for seed in SEEDS:
        scores=[]
        for mode in ('best','single'):
            with np.load(OLD/f'{w}_{seed}_hy_{mode}.npz') as f:
                raw=f['scores']
                order=np.argsort(-raw,axis=1,kind='stable')
                vals=[]
                off=0
                for d in WINDOWS[w]:
                    with np.load(ROOT/f'day_{d}_{seed}.npz') as pack:
                        end=off+len(pack['users'])
                        np.testing.assert_array_equal(pack['users'],f['users'][off:end])
                        vals.append(metrics(order[off:end],pack['y'][:,:,0],pack['new'],pack['size']))
                        off=end
                scores.append(np.concatenate(vals))
        delta.append(scores[0]-scores[1])
    p=np.concatenate(profiles)
    diff=np.mean(delta,0)
    result={}
    for j,field in enumerate(('long','click','like')):
        z=p[:,j]
        valid=z[:,0]>0
        total=z[:,0].sum()
        res=dict(events=int(total),oldest_days=np.quantile(z[valid,1],[.25,.5,.75]).tolist(),
                 fractions=(z[:,2:].sum(0)/total).tolist())
        if j:
            for col,label in [(2,'row'),(4,'older')]:
                rate=z[:,col]/np.maximum(1,z[:,0])
                low,high=np.quantile(rate[valid],[.25,.75])
                groups=[valid&(rate<=low),valid&(rate>=high)&(rate>low)]
                res[label]=dict(cuts=[low,high],groups=[[int(g.sum()),*diff[g,:2].mean(0)] for g in groups if g.any()])
        result[field]=res
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    events,_=read()
    events=events.reset_index(drop=True)
    for d in list(range(20220412,20220431))+WINDOWS['may']:
        cutoff=midnight(d)
        seq=np.load(OLD/f'seq{d}.npy')
        ids=np.zeros(seq.shape[:2],np.int64)
        vid=np.zeros_like(ids)
        age=np.zeros_like(ids)
        off=0
        for field,n in STREAMS:
            selected=events[(events.time_ms<cutoff)&events[field].eq(1)].groupby('user_id',sort=False).tail(n)
            ix=selected.user_id.to_numpy(),off+selected.groupby('user_id').cumcount(ascending=False).to_numpy()
            ids[ix]=selected.index.to_numpy()+1
            vid[ix]=selected.video_id.to_numpy()+1
            age[ix]=1+(cutoff-selected.time_ms.to_numpy()-1)//1000
            off+=n
        np.testing.assert_array_equal(age,seq[:,:,2])
        np.save(OUT/f'flags{d}.npy',masks(ids,vid,age))
        print(d,flush=True)
    results={w:audit(w) for w in WINDOWS}
    print(results,flush=True)
    (ROOT.parent/'p3i_audit.json').write_text(json.dumps(results,indent=2))
