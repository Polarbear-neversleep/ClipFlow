"""Paired P1c evaluation across seeds; no evaluation feedback used in training."""
import json
import argparse
from collections import defaultdict

import numpy as np

from clipflow.retrieval.tower_variants import ROOT, MODES, DATES, SEEDS
from experiments.kr1k.tower_control import protect
from experiments.kr1k.evaluate_channels import clean, measure, summarize
from experiments.kr1k.recall_p1 import merge, intervals


def day_scores(day, seed, modes):
    with np.load(f"runs/ch_{day}.npz") as f:
        c = dict(f)
    ids = c["users"]
    targets = np.split(c["truth"],np.cumsum(c["size"])[:-1])
    scores = defaultdict(dict)
    baseline = c["base"].tolist()
    reference = [set(t).intersection(b) for t,b in zip(targets,baseline)]
    for i,u in enumerate(ids):
        scores["p1"][u] = measure(set(targets[i]),reference[i],baseline[i])
    for mode in modes:
        with np.load(ROOT/f"{day}_{seed}_{mode}.npz") as f:
            for key in ("fast","users"):
                np.testing.assert_array_equal(f[key],c[key])
            logits, top = f["logits"], f["top"]
        weighted = c["prior"]*np.exp(.25*logits)
        ranks = np.argsort(-weighted,axis=1,kind="stable")[:,:100]
        for i,u in enumerate(ids):
            raw = merge(c["fast"][ranks[i]],clean(c["author"][i]))
            for name,pool in [("exact",top[i].tolist()),("blend",raw),
                              ("guard",protect(baseline[i],raw))]:
                scores[mode+"_"+name][u] = measure(set(targets[i]),reference[i],pool)
    return scores


def paired(days,base):
    subset = [{base:d[base],**{k:v for k,v in d.items() if k!=base}} for d in days]
    return intervals(subset,base)


def evaluate(window,extended=False):
    dates = DATES[:4] if window=="may" else DATES[4:]
    days,detail = [],{}
    for day in dates:
        modes = MODES+("time_attention",) if extended else MODES
        seeds = [day_scores(day,s,modes) for s in SEEDS]
        detail[day] = {s:summarize([x]) for s,x in zip(SEEDS,seeds)}
        avg = {k:{u:np.mean([x[k][u][:2] for x in seeds],axis=0) for u in m}
               for k,m in seeds[0].items()}
        days.append(avg)
        print(day,"done",flush=True)
    rows = {}
    for k in days[0]:
        a = np.stack([np.mean(list(d[k].values()),axis=0) for d in days])
        rows[k] = dict(r100=a[:,0].mean(),n10=a[:,1].mean(),
                       daily_recall=a[:,0].tolist(),daily_ndcg=a[:,1].tolist())
    report = dict(mean=rows,daily=detail,
                  audit={d:json.loads((ROOT/f"audit_{d}.json").read_text()) for d in dates},
                  paired={k:paired(days,k) for k in ["p1","base_guard","random_guard","base_exact","time_guard","time_blend","time_exact"]})
    (ROOT.parent/f"v2_{window}.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,r in rows.items():
        print(k,round(r["r100"]*100,5),round(r["n10"],6),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window", choices=["may","april"])
    parser.add_argument("--extended",action="store_true")
    args = parser.parse_args()
    evaluate(args.window,args.extended)
