"""CPU retrieval experiments. No event with date >= May 6 is read."""
from collections import defaultdict
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from clipflow.evaluation.metrics import recall_at_k, recommendation_ndcg_at_k

MS = 86400000
OFFSET = 8*3600000
BASE = "pop24"


def midnight(day):
    return pd.Timestamp(str(day), tz="Asia/Shanghai").value//1000000


def partition(events, day, clock):
    t = midnight(day)
    if clock == "date":
        return events[events.date < day], events[events.date == day]
    if day >= 20220505:
        raise ValueError("full UTC+8 day would require reading sealed May 6 rows")
    return events[events.time_ms < t], events[events.time_ms.between(t, t+MS-1)]


def popular(v, weights=None):
    count = np.bincount(v, weights=weights)
    idx = np.flatnonzero(count)
    return idx[np.argsort(-count[idx], kind="stable")], count


def merge(main, extra, quota=10):
    # Replace the tail only. Overlapping personal candidates do not consume slots.
    lead = main[:100-quota].tolist()
    return list(dict.fromkeys(lead+list(extra)+main[100-quota:100].tolist()))[:100]


def compare(truth, ranked, ref, warm, first):
    assert len(ranked)==len(set(ranked))==100
    hits = truth.intersection(ranked)
    return [recall_at_k(ranked, truth, 100), recommendation_ndcg_at_k(ranked,truth,10),
            len(hits-ref), len(ref-hits), len(hits & warm)/len(warm) if warm else np.nan,
            float(first in ranked) if first is not None else np.nan]


def day_run(events, items, day, clock):
    before, today = partition(events,day,clock)
    t = midnight(day)
    gt = today[today.long_view==1].groupby("user_id").video_id.agg(list)
    prev = before[before.long_view==1]
    recent = prev[prev.date==prev.date.max()] if clock=="date" else prev[prev.time_ms>=t-MS]
    pop, _ = popular(recent.video_id)
    seen = pd.Index(before.video_id.unique())
    tags, authors, dates = items
    methods = {BASE:pop}
    if clock=="timestamp":
        assert before.time_ms.max() < today.time_ms.min()
        for hours in (6,12,72,168):
            v = prev[prev.time_ms>=t-hours*3600000]
            methods[f"pop{hours}"] = popular(v.video_id)[0]
        v = prev[prev.time_ms>=t-7*MS]
        for half in (3,6,12,24):
            ids, counts = popular(v.video_id, np.exp2((v.time_ms.to_numpy()-t)/(half*3600000)))
            methods[f"decay{half}"] = ids
            if half==3:
                fast = ids[:2000]
                fast_scores = counts[fast]
            if half==6:
                scores = counts
        exposure = before[before.time_ms>=t-MS]
        methods["exposure24"] = popular(exposure.video_id)[0]
        top = methods["decay6"][:2000]
        recent_auth = defaultdict(list)
        for video in methods["decay6"]:
            a = authors[video]
            if a >= 0:
                recent_auth[a].append(video)
    histories = prev.groupby("user_id").video_id.agg(list)
    checks, results = [], defaultdict(dict)
    for u, ordered in gt.items():
        truth = set(ordered)
        history = histories.get(u, [])
        watched = set(history)
        first = next((v for v in ordered if v not in watched), None)
        warm = {v for v in truth if v in seen}
        missing = list(truth-warm)
        uploads = dates[missing]
        checks.append([len(warm)/len(truth),len(truth & watched)/len(truth),
                       ((uploads>0)&(uploads<day)).sum()/len(truth),
                       (uploads==day).sum()/len(truth), (uploads>day).sum()/len(truth),
                       (uploads==0).sum()/len(truth),
                       float(first in seen) if first is not None else np.nan])
        ref = truth.intersection(pop[:100])
        pools = {k:v[:100].tolist() for k,v in methods.items()}
        if clock=="timestamp":
            hist = np.array(history[-100:],dtype=int)
            freq = np.bincount(tags[hist], minlength=128)
            # Rerank a fixed popularity shortlist using a smoothed tag preference.
            boost = 1+freq[tags[top]]/10
            pools["tag"] = top[np.argsort(-scores[top]*boost,kind="stable")[:100]].tolist()
            preferred = pd.Series(authors[hist]).value_counts().head(20).index
            personal = [v for a in preferred for v in recent_auth.get(a,[]) if v not in watched]
            pools["author10"] = merge(top,personal)
            pools["unseen"] = [v for v in top if v not in watched][:100]
            pools["author_unseen"] = merge(np.array(pools["unseen"]),personal)
            pools["tag_unseen"] = [v for v in top[np.argsort(-scores[top]*boost,kind="stable")]
                                   if v not in watched][:100]
            by_tag = fast[np.argsort(-fast_scores*(1+freq[tags[fast]]/10),kind="stable")]
            pools["fast_tag"] = by_tag[:100].tolist()
            for name, ranking in [("fast",fast),("fast_tag",by_tag)]:
                clean = [v for v in ranking if v not in watched][:100]
                pools[name+"_unseen"] = clean
                pools[name+"_author"] = merge(np.asarray(clean), personal)
        for name, ids in pools.items():
            results[name][int(u)] = compare(truth,ids,ref,warm,first)
    keys = ["coverage","repeat","older_unobserved","same_day","future_date","unknown","first_warm"]
    info = dict(zip(keys,np.nanmean(checks,axis=0).tolist()),users=len(gt),
                rows=len(today),overlap_ms=int(before.time_ms.max()-today.time_ms.min()))
    print(day,clock,info,flush=True)
    return info,results


def aggregate(days):
    names = list(days[0])
    rows = {}
    fields = ["r100","n10","new_hits","lost_hits","warm_r100","first_hit100"]
    for m in names:
        daily = [np.array(list(day[m].values())) for day in days]
        a = np.stack([np.nanmean(v,axis=0) for v in daily])
        rows[m] = dict(zip(fields,a.mean(0).tolist()))
        for j in (2,3):
            rows[m][fields[j]] = int(sum(v[:,j].sum() for v in daily))
    return rows


def intervals(days, baseline=BASE):
    # Paired bootstrap by user across days, retaining each day's active set.
    users = sorted(set().union(*(d[baseline] for d in days)))
    rng = np.random.default_rng(2026)
    w = rng.multinomial(len(users),np.ones(len(users))/len(users),size=2000).astype(float)
    delta = 0
    for d in days:
        ids = [u for u in users if u in d[baseline]]
        assert next(iter(d)) == baseline
        values = np.array([[d[m][u][:2] for m in d] for u in ids])
        weights = w[:,[u in d[baseline] for u in users]]
        weights /= weights.sum(1,keepdims=True)
        delta += weights @ (values-values[:,0:1]).reshape(len(ids),-1) / len(days)
    q = np.quantile(delta,[.025,.975],axis=0).reshape(2,-1,2)
    return {m:{"r100":q[:,i,0].tolist(),"n10":q[:,i,1].tolist()} for i,m in enumerate(days[0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--earlier", action="store_true", help="April 26-29 temporal cross-check")
    earlier = parser.parse_args().earlier
    events = pd.read_parquet("data/events.parquet",filters=[("date","<",20220506),("is_rand","=",0)])
    events.sort_values(["time_ms","video_id"],inplace=True,kind="stable")
    counts = events.groupby("date").time_ms
    drift = {int(day):int((ts<midnight(day)).sum()) for day,ts in counts}
    items = pd.read_parquet("data/items.parquet").set_index("video_id")
    items["upload_dt"] = pd.read_parquet("data/upload.parquet").set_index("video_id").upload_dt
    items = items.reindex(range(max(events.video_id.max(),items.index.max())+1))
    arrays = [(items.tag.fillna(-1).astype(int)+1).to_numpy(),
              items.author_id.fillna(-1).astype(int).to_numpy(),items.upload_dt.fillna(0).astype(int).to_numpy()]
    result = {"earlier_than_date":drift, "daily":{}}
    days = []
    windows = [("date",[20220504,20220505]),("timestamp",[20220501,20220502,20220503,20220504])]
    if earlier:
        windows = [("timestamp",[20220426,20220427,20220428,20220429])]
    for clock, dates in windows:
        for day in dates:
            info, runs = day_run(events,arrays,day,clock)
            result["daily"][f"{clock}_{day}"] = {"audit":info,"metrics":aggregate([runs])}
            if clock=="timestamp":
                days.append(runs)
    result["mean"] = aggregate(days)
    result["paired95_vs_pop24"] = intervals(days)
    Path("runs").mkdir(exist_ok=True)
    name = "recall_earlier" if earlier else "recall_p1"
    Path(f"runs/{name}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for name, row in result["mean"].items():
        print(name,round(row["r100"],7),round(row["n10"],7),flush=True)


if __name__=="__main__":
    main()
