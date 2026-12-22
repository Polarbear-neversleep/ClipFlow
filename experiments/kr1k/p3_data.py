"""Build identical point-in-time query packs for all rankers."""
import sys
import hashlib
from pathlib import Path

import numpy as np
from experiments.kr1k.channels import read, midnight, MS, DATES
from experiments.kr1k.handoff import ROOT as OLD, WINDOWS, SEEDS
from experiments.kr1k.candidate_rank import common, features
from experiments.kr1k.evaluate_channels import clean
from experiments.kr1k.recall_p1 import merge
from clipflow.retrieval.tower_variants import ROOT as V2

ROOT = Path("runs/p3")
TRAIN = {"april":[20220422,20220423,20220424,20220425],
         "may":[20220427,20220428,20220429,20220430]}
DAYS = sorted(set(DATES+sum(TRAIN.values(),[])))
LABELS = ["long_view","is_click","is_like"]


def restore(c,day,seed):
    with np.load(V2/f"{day}_{seed}_time.npz") as f:
        for k in ("fast","users"):
            np.testing.assert_array_equal(c[k],f[k])
        scores = f["logits"]
    order = np.argsort(-c["prior"]*np.exp(.25*scores),axis=1,kind="stable")
    pools = np.array([merge(c["fast"][r[:100]],clean(a)) for r,a in zip(order,c["author"])])
    if day in DATES:
        with np.load(OLD/f"{day}_{seed}.npz") as p:
            np.testing.assert_array_equal(p["pools"][2],pools)
            for k in ("users","truth","size"):
                np.testing.assert_array_equal(c[k],p[k])
    # Missing tower scores correspond to candidates outside the hot shortlist.
    lut = {v:i for i,v in enumerate(c["fast"])}
    ids = np.array([[lut.get(v,-1) for v in row] for row in pools])
    logits = np.where(ids>=0,np.take_along_axis(scores,ids,axis=1),0)
    return pools,logits,ids>=0


def build_day(day,events,items):
    t = midnight(day)
    authors = items.author_id.fillna(-1).astype(int).to_numpy()
    tags = items.tag.fillna(-1).astype(int).to_numpy()+1
    duration = items.video_duration.fillna(0).to_numpy()
    buckets = np.digitize(duration,[1,5000,10000,20000,30000,60000,120000])+1
    with np.load(f"runs/ch_{day}.npz") as f:
        c = dict(f)
    users = c["users"]
    raw,stats,hist = common(events,t,authors,tags)
    assert raw[0].time_ms.max()<t
    target = events[events.time_ms.between(t,t+MS-1)]
    outcomes = [target[target[k].eq(1)].groupby("user_id").video_id.agg(set) for k in LABELS]
    np.testing.assert_array_equal(outcomes[0].index,users)
    history = np.zeros((len(users),50,2),np.int32)
    for i,u in enumerate(users):
        v = np.asarray(hist.get(u,[])[-50:],int)
        history[i,:len(v)] = np.stack([tags[v]+1,buckets[v]],axis=1)
    for seed in SEEDS:
        pools,logits,covered = restore(c,day,seed)
        y = np.zeros((*pools.shape,3),np.float32)
        for j,mapping in enumerate(outcomes):
            for i,u in enumerate(users):
                truth = mapping.get(u,set())
                y[i,:,j] = [v in truth for v in pools[i]]
        full = np.split(c["truth"],np.cumsum(c["size"])[:-1])
        for i,(u,row) in enumerate(zip(users,pools)):
            assert len(set(row))==100 and set(full[i])==outcomes[0][u]
        new = np.array([[v not in ref for v in row] for ref,row in zip(c["base"],pools)])
        feat = features(pools,users,stats,hist,authors,tags,duration)
        for k in feat.columns:
            if k not in ("tail","rate","growth"):
                feat[k] = np.log1p(feat[k])
        feat["tower"] = logits.ravel()
        feat["covered"] = covered.ravel()
        # 'new' deliberately excluded from features to evaluate transfer separately.
        dense = feat.to_numpy(np.float32).reshape(len(users),100,-1)
        assert np.isfinite(dense).all()
        np.savez(ROOT/f"day_{day}_{seed}.npz",users=users,history=history,
                 items=np.stack([tags[pools]+1,buckets[pools]],axis=-1).astype(np.int32),
                 dense=dense,y=y,new=new,size=c["size"],pool=pools,columns=np.asarray(feat.columns.tolist()))
        print(day,seed,y.sum((0,1)),hashlib.sha256(pools.tobytes()).hexdigest()[:12],flush=True)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    events,items = read()
    for d in sys.argv[1:]:
        build_day(int(d),events,items)
