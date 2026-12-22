"""Frozen-pool evaluation. Same tie rule, same 50/50 RRF, full daily denominator."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.kr1k.p3_train import ROOT, WINDOWS, SEEDS, MODES, TRAIN
from experiments.kr1k.candidate_rank import train


def metrics(order,y,new,size):
    t = order[:,:10]
    hits = np.take_along_axis(y,t,1)
    added = hits*np.take_along_axis(new,t,1)
    discount = 1/np.log2(np.arange(2,12))
    ideal = discount.cumsum()[np.minimum(size,10)-1]
    return np.column_stack([hits.sum(1)/size,(hits@discount)/ideal,hits[:,0],
                            hits.sum(1),added.sum(1),(new*y).sum(1)])


def orders(score):
    rank = np.argsort(-score,axis=1,kind="stable")
    mixed = .5/(10+np.arange(score.shape[1]))+.5/(10+np.argsort(rank,axis=1))
    return rank,np.argsort(-mixed,axis=1,kind="stable")


def tree(window,seed):
    dense,labels = [],[]
    for d in TRAIN[window]:
        with np.load(ROOT/f"day_{d}_{seed}.npz") as c:
            dense.append(c["dense"])
            labels.append(c["y"][:,:,0])
            cols = c["columns"].tolist()
    frame = pd.DataFrame(np.concatenate(dense).reshape(-1,len(cols)),columns=cols)
    m = train(frame,np.concatenate(labels).ravel(),cols)
    m.booster_.save_model(str(ROOT/f"{window}_{seed}_tree.txt"))
    return m,cols


def detail(window,seed,models,previous):
    tree_model,cols = tree(window,seed)
    paths = {}
    for name in models:
        with np.load(ROOT/f"{window}_{seed}_{name}.npz") as f:
            paths[name] = dict(f)
    offset = 0
    for day in WINDOWS[window]:
        with np.load(ROOT/f"day_{day}_{seed}.npz") as c:
            y,new,size,users = c["y"][:,:,0],c["new"],c["size"],c["users"]
            x = c["dense"].reshape(-1,len(cols))
            pool = c["pool"]
        with np.load(f"runs/p2/{day}_{seed}.npz") as f:
            np.testing.assert_array_equal(pool,f["pools"][2])
            np.testing.assert_array_equal(users,f["users"])
            assert np.array_equal(new,np.array([[v not in r for v in row] for row,r in zip(pool,f["pools"][0])]))
        with np.load(f"runs/p2/trees_{day}_{seed}.npz") as f:
            scores = {"p2":f["no_rank"][2]}
        end = offset+len(users)
        for name,p in paths.items():
            np.testing.assert_array_equal(p["users"][offset:end],users)
            scores[name] = p["scores"][offset:end]
        scores["tree"] = tree_model.predict(pd.DataFrame(x,columns=cols)).reshape(y.shape)
        offset = end
        out = {"raw":metrics(np.broadcast_to(np.arange(100),y.shape),y,new,size)}
        for name,score in scores.items():
            assert np.isfinite(score).all()
            for key,order in zip([name,name+"_rrf"],orders(score)):
                out[key] = metrics(order,y,new,size)
        ref = previous[window]["daily"][str(day)][str(seed)]["time_blend50"]
        np.testing.assert_allclose(out["p2_rrf"].mean(0)[:3],[ref[k] for k in ["recall10","ndcg10","hit1"]],atol=1e-10)
        assert out["p2_rrf"][:,4].sum()==ref["new_to10"]
        yield day,users,out


def stats(x):
    return [*x[:,:3].mean(0).tolist(),*x[:,3:].sum(0).tolist()]


def window_results(window,models,previous):
    daily = {}
    for seed in SEEDS:
        for d,u,out in detail(window,seed,models,previous):
            daily.setdefault(d,{})[seed] = (u,out)
    keys = list(next(iter(daily.values()))[SEEDS[0]][1])
    rng = np.random.default_rng(2026)
    universe = np.unique(np.concatenate([v[SEEDS[0]][0] for v in daily.values()]))
    w = rng.multinomial(len(universe),np.ones(len(universe))/len(universe),size=2000).astype(float)
    samples = 0
    totals = []
    perday = {}
    for d,v in daily.items():
        ids = v[SEEDS[0]][0]
        np.testing.assert_array_equal(ids,v[SEEDS[1]][0])
        perday[d] = {seed:{k:stats(rows[k]) for k in keys} for seed,(_,rows) in v.items()}
        x = np.mean([np.stack([r[k] for k in keys],axis=1) for _,r in v.values()],axis=0)
        totals.append(np.array([stats(x[:,i]) for i in range(len(keys))]))
        weights = w[:,np.searchsorted(universe,ids)]
        weights /= weights.sum(1,keepdims=True)
        samples += weights@x[:,:,:2].reshape(len(ids),-1)/len(daily)
    samples = samples.reshape(len(w),len(keys),2)
    means = np.mean(totals,axis=0)
    means[:,3:] *= len(daily)
    ci = {}
    for i,k in enumerate(keys):
        ci[k] = {ref:np.quantile(samples[:,i]-samples[:,keys.index(ref)],[.025,.975],axis=0).T.tolist()
                 for ref in ("raw","p2_rrf","din","din_rrf","shared","shared_rrf","tree_rrf")}
        print(window,k,*np.round(means[i],7),flush=True)
    return dict(mean=dict(zip(keys,means.tolist())),daily=perday,ci=ci)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",default=MODES,choices=MODES)
    args=parser.parse_args()
    previous=json.loads(Path("runs/handoff.json").read_text())
    result={w:window_results(w,args.models,previous) for w in WINDOWS}
    result["fields"]=["recall10","ndcg10","hit1","hits10","new_to10","new100"]
    Path("runs/p3_results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
