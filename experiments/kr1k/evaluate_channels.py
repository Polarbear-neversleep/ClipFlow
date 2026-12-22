"""Only this step uses targets to compute scores. Paired differences vs frozen P1."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from experiments.kr1k.channels import DATES
from clipflow.retrieval.tower import SEEDS
from experiments.kr1k.recall_p1 import merge, intervals
from clipflow.evaluation.metrics import recall_at_k, recommendation_ndcg_at_k


def clean(ids):
    return [v for v in ids if v>=0]


def mix(base, extra, quota):
    # Protect the author tail. Replace the last quota positions of the popularity head.
    extra = [v for v in extra if v not in base]
    n = min(quota,len(extra))
    return base[:90-n]+extra[:n]+base[90:]


def measure(truth, ref, ids):
    assert len(ids)==len(set(ids))==100 and min(ids)>=0
    hits = truth.intersection(ids)
    return [recall_at_k(ids,truth,100),recommendation_ndcg_at_k(ids,truth,10),
            len(hits-ref),len(ref-hits),len(hits)]


def summarize(days):
    out = {}
    for m in days[0]:
        daily = [np.array(list(day[m].values())) for day in days]
        r,n = np.mean([d[:,:2].mean(0) for d in daily],axis=0)
        add,lost,hits = np.concatenate(daily)[:,2:].sum(0)
        out[m] = dict(r100=r,n10=n,added=int(add),lost=int(lost),hits=int(hits))
    return out


def evaluate(day,seed):
    with np.load(f"runs/ch_{day}.npz") as f:
        c = dict(f)
    with np.load(f"runs/tower_{day}_{seed}.npz") as f:
        t = dict(f)
    for k in ("users","fast"):
        np.testing.assert_array_equal(t[k],c[k])
    targets = np.split(c["truth"],np.cumsum(c["size"])[:-1])
    output = defaultdict(dict)
    cold = 0
    for i,uid in enumerate(c["users"]):
        truth = set(targets[i])
        base = c["base"][i].tolist()
        ref = truth.intersection(base)
        author = clean(c["author"][i])
        pools = {"p1":base}
        for name, ids in [("cf",clean(c["cf"][i])),("seq",clean(c["seq"][i])),
                          ("tower",t["top"][i].tolist())]:
            pools[name] = list(dict.fromkeys(ids+base))[:100]
            for quota in (5,10):
                pools[f"{name}_{quota}"] = mix(base,ids,quota)
        cold += len(truth.intersection(t["top"][i][t["no_long_view"][i]]))
        prior = c["prior"][i]
        for strength in (.25,.5,1.):
            scores = prior*np.exp(strength*t["logits"][i])
            head = c["fast"][np.argsort(-scores,kind="stable")[:100]]
            pools[f"prior_x_tower_{strength}"] = merge(head,author)
        for name,ids in pools.items():
            output[name][int(uid)] = measure(truth,ref,ids)
    info = dict(loss=t["loss"].tolist(),previous_day_catalog=int(t["catalog"]),
                tower_no_long_view_hits=cold,tower_no_long_view_slots=int(t["no_long_view"].sum()))
    return output,info


def run():
    out = {}
    for window, dates, filename in [("may",DATES[:4],"recall_p1"),("april",DATES[4:],"recall_earlier")]:
        old = json.loads(Path(f"runs/{filename}.json").read_text())
        out[window] = {}
        for seed in SEEDS:
            daily = {}
            days = []
            for day in dates:
                rows,info = evaluate(day,seed)
                days.append(rows)
                report = summarize([rows])
                ref = old["daily"][f"timestamp_{day}"]["metrics"]["fast_tag_author"]
                for k in ("r100","n10"):
                    np.testing.assert_allclose(report["p1"][k],ref[k],atol=1e-10)
                daily[day] = dict(metrics=report,**info)
                print(window,seed,day,"baseline verified",flush=True)
            out[window][seed] = dict(daily=daily,mean=summarize(days),ci=intervals(days,"p1"))
            print(window, seed, {k:round(v["r100"],6) for k,v in summarize(days).items()},flush=True)
    Path("runs/channels.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    run()
