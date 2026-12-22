"""End-to-end replay with paired attribution of new and displaced hits."""
import json
from pathlib import Path

import numpy as np

from experiments.kr1k.handoff import POOLS, ROOT, SEEDS, WINDOWS

FIELDS = ["recall10","ndcg10","hit1","hits10","new100","lost100","new_to10","lost_from10","hits100","recall100"]


def compare(pools,truth,size,order):
    # Full daily denominator includes inaccessible videos.
    target = np.split(truth,np.cumsum(size)[:-1])
    discounts = 1/np.log2(np.arange(2,12))
    ideal = discounts.cumsum()[np.minimum(size,10)-1]
    all_hits = [[set(p).intersection(t) for p,t in zip(pool,target)] for pool in pools]
    result = []
    for j,pool in enumerate(pools):
        top = np.take_along_axis(pool,order[j,:,:10],axis=1)
        flags = np.array([[v in g for v in row] for row,g in zip(top,all_hits[j])])
        if j==0:
            base10 = [set(row).intersection(g) for row,g in zip(top,all_hits[0])]
        nums = np.array([(len(g-b),len(b-g),len((g-b).intersection(row)),len(bt-g),len(g))
                         for g,b,bt,row in zip(all_hits[j],all_hits[0],base10,top)])
        result.append(np.column_stack([flags.sum(1)/size,flags@discounts/ideal,flags[:,0],
                                       flags.sum(1),nums,nums[:,-1]/size]))
    return np.stack(result)


def evaluate(day,seed):
    with np.load(ROOT/f"{day}_{seed}.npz") as f:
        pools, users, truth, size = f["pools"], f["users"], f["truth"], f["size"]
        pred = {k:f[k] for k in ("mean","din")}
    with np.load(ROOT/f"trees_{day}_{seed}.npz") as f:
        pred.update(dict(f))
    index = np.broadcast_to(np.arange(100),pools.shape)
    orders = {"raw":index}
    for name,score in pred.items():
        assert np.isfinite(score).all()
        order = np.argsort(-score,axis=-1,kind="stable")
        orders[name] = order
        if name=="no_rank":
            for width in (50,100):
                # Lock the first three, let candidate-trained model fill slots 4-10.
                local = np.argsort(-score[:,:,3:width],axis=-1,kind="stable")+3
                orders[f"head3_{width}"] = np.concatenate(
                    [index[:,:,:3],local,index[:,:,width:]],axis=-1)
            orders["blend50"] = np.argsort(-(.5/(10+index)+.5/(10+np.argsort(order,axis=-1))),
                                             axis=-1,kind="stable")
            # Restrict before ranking. The model scores each item independently.
            sub = np.argsort(-score[:,:,:50],axis=-1,kind="stable")
            z = .5/(10+index[:,:,:50])+.5/(10+np.argsort(sub,axis=-1))
            orders["rrf_half_pool"] = np.concatenate(
                [np.argsort(-z,axis=-1,kind="stable"),index[:,:,50:]],axis=-1)
        if name in ("din","full"):
            # Fixed reciprocal-rank blend. Original rank dominates with 80% weight.
            mixed = .8/(10+index)+.2/(10+np.argsort(order,axis=-1))
            orders[name+"_rrf"] = np.argsort(-mixed,axis=-1,kind="stable")
    out = {}
    for name,order in orders.items():
        for route,mat in zip(POOLS,compare(pools,truth,size,order)):
            out[route+"_"+name] = mat
    return users,out


def summary(mat):
    return dict(zip(FIELDS,[float(np.sum(col) if 3<=i<=8 else np.mean(col)) for i,col in enumerate(mat.T)]))


def paired(days):
    keys = list(days[0][1])
    rng = np.random.default_rng(2026)
    users = sorted(set().union(*(u for u,_ in days)))
    w = rng.multinomial(len(users),np.ones(len(users))/len(users),size=2000).astype(float)
    samples = 0
    for u,d in days:
        idx = np.searchsorted(users,u)
        weights = w[:,idx]
        a = np.stack([d[k][:,:2] for k in keys],axis=1)
        samples += (weights@a.reshape(len(u),-1))/weights.sum(1,keepdims=True)/len(days)
    samples = samples.reshape(len(w),len(keys),2)
    ci = {}
    for i,k in enumerate(keys):
        route,ranker = k.split("_",1)
        ci[k] = {ref:np.quantile(samples[:,i]-samples[:,keys.index(ref)],[.025,.975],axis=0).T.tolist()
                 for ref in dict.fromkeys(["p1_raw",route+"_raw","p1_"+ranker,"base_"+ranker,route+"_blend50"])}
    return ci


def run():
    report = {}
    for window,dates in WINDOWS.items():
        prev = json.loads(Path(f"runs/v2_{window}.json").read_text())
        days,details = [],{}
        for day in dates:
            details[day] = {}
            seeds = []
            for seed in SEEDS:
                users,rows = evaluate(day,seed)
                seeds.append(rows)
                daily = {k:summary(v) for k,v in rows.items()}
                for route,old in zip(POOLS,["p1","base_blend","time_blend"]):
                    ref = prev["daily"][str(day)][str(seed)][old]
                    for k1,k2 in [("recall100","r100"),("ndcg10","n10")]:
                        np.testing.assert_allclose(daily[route+"_raw"][k1],ref[k2],atol=1e-10)
                details[day][seed] = daily
            days.append((users,{k:(seeds[0][k]+seeds[1][k])/2 for k in seeds[0]}))
            print(day,"verified",flush=True)
        avg = {}
        for k in days[0][1]:
            values = np.array([list(summary(d[k]).values()) for _,d in days])
            avg[k] = dict(zip(FIELDS,[float(col.sum() if 3<=i<=8 else col.mean()) for i,col in enumerate(values.T)]))
            print(window,k,*[round(avg[k][field],6) for field in ("recall10","ndcg10","new_to10","lost_from10")])
        report[window] = dict(mean=avg,daily=details,paired95=paired(days))
    Path("runs/handoff.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
