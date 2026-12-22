"""P2 controlled candidate learning. Unobserved items have zero *logged* gain."""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from experiments.kr1k.channels import read, midnight, MS, N, preference
from experiments.kr1k.recall_p1 import merge, popular
from experiments.kr1k.handoff import ROOT, WINDOWS, SEEDS, POOLS


def snapshot(events,t):
    before = events[events.time_ms<t]
    pos = before[before.long_view==1]
    week = pos[pos.time_ms>=t-7*MS]
    age = week.time_ms.to_numpy()-t
    ids,heat = popular(week.video_id,np.exp2(age/(3*3600000)))
    other,_ = popular(week.video_id,np.exp2(age/(6*3600000)))
    return before,pos,ids[:2000],heat,other


def baseline(pos,fast,heat,other,authors,tags,users):
    lookup = defaultdict(list)
    for v in other:
        if authors[v]>=0:
            lookup[authors[v]].append(v)
    histories = pos.groupby("user_id").video_id.agg(list)
    out = []
    for u in users:
        hist = histories.get(u,[])
        counts,extra = preference(hist,authors,tags,lookup)
        blocked = set(hist)
        score = heat[fast]*(1+counts[tags[fast]]/10)
        ranked = fast[np.argsort(-score,kind="stable")]
        pool = np.array([v for v in ranked if v not in blocked][:100])
        out.append(merge(pool,extra))
    return np.array(out)


def common(events,t,authors,tags):
    before,pos,fast,heat,other = snapshot(events,t)
    day = before[before.time_ms>=t-MS]
    latest = day[day.long_view==1]
    def count(df):
        return np.bincount(df.video_id,minlength=len(authors)).astype(np.float32)
    dense = np.zeros(len(authors),np.float32)
    dense[:len(heat)] = heat
    stats = (dense,count(day),count(latest),count(latest[latest.time_ms>=t-6*3600000]),
             count(latest[latest.time_ms>=t-3600000]))
    hist = pos.groupby("user_id").tail(100).groupby("user_id").video_id.agg(list)
    return (pos,fast,heat,other),stats,hist


def features(pool,users,stats,hist,authors,tags,duration):
    heat,exp,v24,v6,v1 = [s[pool] for s in stats]
    tag_n,author_n = np.zeros_like(heat),np.zeros_like(heat)
    for i,u in enumerate(users):
        h = np.asarray(hist.get(u,[]),int)
        tag_n[i] = np.bincount(tags[h],minlength=128)[tags[pool[i]]]
        a,n = np.unique(authors[h],return_counts=True)
        lookup = dict(zip(a,n))
        author_n[i] = [lookup.get(v,0) if v>=0 else 0 for v in authors[pool[i]]]
    rank = np.broadcast_to(np.arange(pool.shape[1]),pool.shape)
    data = dict(rank=rank,tail=rank>=90,prior=heat*(1+tag_n/10),
                heat=heat,exposures=exp,views=v24,recent=v6,hour=v1,
                growth=np.log1p(v6)-np.log1p((v24-v6)/3),rate=(v24+1)/(exp+5),
                tag_count=tag_n,author_count=author_n,duration=duration[pool])
    return pd.DataFrame({k:v.ravel() for k,v in data.items()})


def train(x,y,cols):
    import lightgbm as lgb
    groups = np.full(len(y)//100,100)
    m = lgb.LGBMRanker(objective="lambdarank",label_gain=[0,1],
        lambdarank_truncation_level=13,num_leaves=15,n_estimators=60,
        learning_rate=.05,min_child_samples=120,reg_lambda=5,verbosity=-1,
        n_jobs=2,deterministic=True,force_col_wise=True,random_state=42)
    return m.fit(x[cols],y,group=groups)


def run(window):
    ROOT.mkdir(exist_ok=True,parents=True)
    events,items = read()
    authors = items.author_id.fillna(-1).astype(int).to_numpy()
    tags = items.tag.fillna(-1).astype(int).to_numpy()+1
    duration = items.video_duration.fillna(0).to_numpy()
    dates = WINDOWS[window]
    x,y = [],[]
    for back in range(4,0,-1):
        t = midnight(dates[0])-back*MS
        target = events[events.time_ms.between(t,t+MS-1)&events.long_view.eq(1)]
        gt = target.groupby("user_id").video_id.agg(set)
        users = gt.index.to_numpy()
        raw,stats,hist = common(events,t,authors,tags)
        pool = baseline(*raw,authors,tags,users)
        x.append(features(pool,users,stats,hist,authors,tags,duration))
        y.extend([int(v in truth) for row,truth in zip(pool,gt) for v in row])
        print(window,back,len(users),sum(y),flush=True)
    x = pd.concat(x,ignore_index=True)
    y = np.asarray(y)
    sets = {"rank_only":["rank","tail","prior"],"full":list(x.columns),
            "no_rank":[k for k in x.columns if k not in ("rank","tail","prior")]}
    models = {k:train(x,y,cols) for k,cols in sets.items()}
    for k,m in models.items():
        m.booster_.save_model(str(ROOT/f"{window}_{k}.txt"))
    for day in dates:
        raw,stats,hist = common(events,midnight(day),authors,tags)
        for seed in SEEDS:
            with np.load(ROOT/f"{day}_{seed}.npz") as f:
                users,pools = f["users"],f["pools"]
            if seed==SEEDS[0]:
                np.testing.assert_array_equal(baseline(*raw,authors,tags,users),pools[0])
            matrix = pd.concat([features(p,users,stats,hist,authors,tags,duration) for p in pools])
            scores = {k:m.predict(matrix[sets[k]]).reshape(pools.shape) for k,m in models.items()}
            np.savez(ROOT/f"trees_{day}_{seed}.npz",**scores)
        print(window,day,"ranked",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window",choices=WINDOWS)
    run(parser.parse_args().window)
