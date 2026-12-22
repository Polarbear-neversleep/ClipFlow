"""Fixed-checkpoint controls; no further fitting or test data."""
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from experiments.kr1k.channels import DATES
from experiments.kr1k.evaluate_channels import SEEDS, clean, measure, summarize
from experiments.kr1k.recall_p1 import merge, intervals


def protect(base, mixed):
    # Preserve the exact candidate set when possible. Keep author tail untouched.
    chosen = list(dict.fromkeys(base[:10]+mixed[:90]))[:90]
    return chosen+mixed[90:] if not set(chosen).intersection(mixed[90:]) else list(
        dict.fromkeys(base[:10]+mixed))[:100]


def rotate(n, day):
    p = np.random.default_rng(day).permutation(n)
    ids = np.empty(n,int)
    ids[p] = np.roll(p,1)
    return ids


def daily(day,seed):
    with np.load(f"runs/ch_{day}.npz") as f:
        c = dict(f)
    with np.load(f"runs/tower_{day}_{seed}.npz") as f:
        logits = f["logits"]
    targets = np.split(c["truth"],np.cumsum(c["size"])[:-1])
    shuffled = rotate(len(targets),day)
    out = defaultdict(dict)
    for i,u in enumerate(c["users"]):
        base = c["base"][i].tolist()
        gt = set(targets[i])
        ref = gt.intersection(base)
        pools = {"p1":base}
        for name,j in [("matched",i),("shuffled",shuffled[i])]:
            scores = c["prior"][i]*np.exp(.25*logits[j])
            head = c["fast"][np.argsort(-scores,kind="stable")[:100]]
            mixed = merge(head,clean(c["author"][i]))
            pools[name] = mixed
            pools[name+"_protected"] = protect(base,mixed)
        for k,ids in pools.items():
            out[k][int(u)] = measure(gt,ref,ids)
    return out


if __name__=="__main__":
    results = {}
    for window,dates in [("may",DATES[:4]),("april",DATES[4:])]:
        results[window] = {}
        for seed in SEEDS:
            days = [daily(day,seed) for day in dates]
            results[window][seed] = dict(mean=summarize(days),ci=intervals(days,"p1"),
                daily={k:summarize([d]) for k,d in zip(dates,days)})
            print(window,seed,results[window][seed]["mean"],flush=True)
    Path("runs/control.json").write_text(json.dumps(results,indent=2))
