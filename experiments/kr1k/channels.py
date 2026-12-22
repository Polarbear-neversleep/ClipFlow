"""P1b. Daily retrieval from strictly prior standard logs, CPU only."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import sparse

from experiments.kr1k.recall_p1 import MS, midnight, partition, popular, merge

DATES = [20220501,20220502,20220503,20220504,20220426,20220427,20220428,20220429]
N = 1000


def matrix(u, v, n):
    a = sparse.csr_matrix((np.ones(len(u),np.float32),(u,v)),shape=(N,n))
    a.data[:] = 1
    return a


def item_cf(log, recent, ids):
    # x_uj is binary. Compute h D^-1/2 X' X D^-1/2 without an item-item matrix.
    n = len(ids)
    x = matrix(log.user_id, np.searchsorted(ids,log.video_id),n)
    h = matrix(recent.user_id,np.searchsorted(ids,recent.video_id),n)
    inv = 1/np.sqrt(np.maximum(x.sum(axis=0).A1,1))
    z = x.multiply(inv).tocsr()
    neighbor = (h @ z.T).tocsr()
    neighbor.setdiag(0)
    neighbor.eliminate_zeros()
    return neighbor, z


def transitions(log, recent):
    # Directed co-visits within five long views and 30 min. No simultaneous pairs.
    u, v, ts = [log[k].to_numpy() for k in ("user_id","video_id","time_ms")]
    wanted = np.zeros(int(v.max())+1,bool)
    wanted[recent.video_id] = True
    lookup = defaultdict(list)
    for lag in range(1,6):
        dt = ts[lag:]-ts[:-lag]
        keep = (u[:-lag]==u[lag:]) & (dt>0) & (dt<=1800000) & wanted[v[:-lag]]
        for a,b in zip(v[:-lag][keep],v[lag:][keep]):
            lookup[a].append((b,1/lag))
    return lookup


def preference(history, authors, tags, by_author):
    hist = np.array(history[-100:],int)
    counts = np.bincount(tags[hist],minlength=128)
    watched = set(history)
    pref = pd.Series(authors[hist]).value_counts().head(20).index
    extra = [v for a in pref for v in by_author.get(a,[]) if v not in watched]
    return counts,extra


def top_sparse(ids, weights, seen, k=100):
    if not len(ids):
        return []
    order = np.lexsort((ids,-weights))
    out = []
    for i in order:
        if ids[i] not in seen:
            out.append(ids[i])
            if len(out)==k:
                break
    return out


def build(events, items, day):
    before, today = partition(events,day,"timestamp")
    t = midnight(day)
    assert before.time_ms.max()<t<=today.time_ms.min()
    pos = before[before.long_view==1]
    v = pos[pos.time_ms>=t-7*MS]
    fast, counts = popular(v.video_id,np.exp2((v.time_ms.to_numpy()-t)/(3*3600000)))
    fast = fast[:2000]
    heat = counts[fast]
    authors, tags = items
    author_map = defaultdict(list)
    for i in popular(v.video_id,np.exp2((v.time_ms.to_numpy()-t)/(6*3600000)))[0]:
        if authors[i]>=0:
            author_map[authors[i]].append(i)
    v = v.sort_values(["user_id","time_ms","video_id"])
    recent = v.groupby("user_id",sort=False).tail(50)
    last = recent.groupby("user_id").video_id.agg(list)
    ids = np.unique(v.video_id)
    neighbor,z = item_cf(v,recent,ids)
    transitions_by_item = transitions(v,recent)
    hist = pos.groupby("user_id").video_id.agg(list)
    gt = today[today.long_view==1].groupby("user_id").video_id.agg(set)
    users = gt.index.to_numpy()
    pack = defaultdict(list)
    for start in range(0,len(users),32):
        group = users[start:start+32]
        scores = (neighbor[group] @ z).tocsr()
        for j,u in enumerate(group):
            history = hist.get(u,[])
            seen = set(history)
            freq,extra = preference(history,authors,tags,author_map)
            blocked = np.array([x in seen for x in fast])
            raw = heat*(1+freq[tags[fast]]/10)
            raw[blocked] = 0
            clean = fast[np.argsort(-raw,kind="stable")[:100]]
            baseline = merge(clean,extra)
            sl = slice(scores.indptr[j],scores.indptr[j+1])
            cf = top_sparse(ids[scores.indices[sl]], scores.data[sl], seen)
            seq = defaultdict(float)
            for age,x in enumerate(reversed(last.get(u,[]))):
                for y,w in transitions_by_item.get(x,[]):
                    seq[y] += w/(1+age/10)
            trans = top_sparse(np.array(list(seq)),np.array(list(seq.values())),seen)
            for k,values in [("cf",cf),("seq",trans),("author",extra[:100])]:
                pack[k].append((values+[-1]*100)[:100])
            pack["base"].append(baseline)
            pack["prior"].append(raw)
            pack["truth"].extend(sorted(gt[u]))
            pack["size"].append(len(gt[u]))
    Path("runs").mkdir(exist_ok=True)
    np.savez(f"runs/ch_{day}.npz",users=users,fast=fast,heat=heat,**pack)
    print(day,len(users),len(ids),"CF / sequence mean candidates",
          *[round((np.array(pack[k])>=0).sum()/len(users),1) for k in ("cf","seq")],flush=True)


def read():
    events = pd.read_parquet("data/events.parquet",filters=[("date","<",20220506),("is_rand","=",0)])
    events.sort_values(["time_ms","video_id"],inplace=True,kind="stable")
    items = pd.read_parquet("data/items.parquet").set_index("video_id")
    items = items.reindex(range(max(events.video_id.max(),items.index.max())+1))
    return events, items


if __name__=="__main__":
    events, items = read()
    arrays = (items.author_id.fillna(-1).astype(int).to_numpy(),(items.tag.fillna(-1).astype(int)+1).to_numpy())
    for day in DATES:
        build(events, arrays, day)
