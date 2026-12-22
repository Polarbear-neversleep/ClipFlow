"""P2: fixed rankers against three P1 candidate pools. CPU, strict midnight."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.kr1k.channels import DATES, N, MS, midnight, read
from experiments.kr1k.pilot import Ranker, inputs, history
from experiments.kr1k.evaluate_channels import clean
from experiments.kr1k.recall_p1 import merge
from clipflow.retrieval.tower_variants import ROOT as V2, SEEDS

ROOT = Path("runs/p2")
WINDOWS = {"may":DATES[:4], "april":DATES[4:]}
POOLS = ("p1","base","time")


def train(mode, seed, sizes, x, y):
    torch.manual_seed(seed)
    model = Ranker(mode,sizes)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    for _ in range(2):
        order = rng.permutation(len(x))
        for i in range(0,len(x),1024):
            idx = order[i:i+1024]
            loss = F.binary_cross_entropy_with_logits(model(torch.from_numpy(x[idx])),torch.from_numpy(y[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def candidates(day,seed):
    with np.load(f"runs/ch_{day}.npz") as f:
        c = dict(f)
    pools = [c["base"]]
    for mode in POOLS[1:]:
        with np.load(V2/f"{day}_{seed}_{mode}.npz") as f:
            for k in ("fast","users"):
                np.testing.assert_array_equal(c[k],f[k])
            weight = c["prior"]*np.exp(.25*f["logits"])
        ranks = np.argsort(-weight,axis=1,kind="stable")[:,:100]
        pools.append(np.asarray([merge(c["fast"][r],clean(a)) for r,a in zip(ranks,c["author"])]))
    return c,np.stack(pools)


def score(models,users,pools,tab,h,tags,duration):
    # Identical inputs get identical predictions regardless of retrieval route.
    uid = np.broadcast_to(users[None,:,None],pools.shape)
    code = (uid.astype(np.int64)*256+tags[pools])*16+duration[pools]
    keys,inverse = np.unique(code.ravel(),return_inverse=True)
    u = keys//4096
    data = np.column_stack([u+1,tab[u],keys//16%256,keys%16,h[u]]).astype("int32")
    result = {}
    with torch.inference_mode():
        for name,m in models.items():
            pred = torch.cat([m(batch)[:,0] for batch in torch.from_numpy(data).split(1024)]).numpy()
            result[name] = pred[inverse].reshape(pools.shape)
    return result


def fit_data(events,start,tags,duration):
    rows = []
    for i in range(4,0,-1):
        t = start-i*MS
        past = events[events.time_ms<t]
        now = events[events.time_ms.between(t,t+MS-1)]
        assert past.time_ms.max()<t<=now.time_ms.min() and now.time_ms.max()<start
        rows.append(inputs(now,history(past,N,tags),tags,duration,t//MS,100000))
    return [np.concatenate(a) for a in zip(*rows)]


def run(window,seed):
    ROOT.mkdir(parents=True,exist_ok=True)
    dates = WINDOWS[window]
    events,items = read()
    tags = items.tag.fillna(-1).astype("int32").to_numpy()+2
    duration = np.digitize(items.video_duration.fillna(0),[1,5000,10000,20000,30000,60000,120000])+1
    assert tags.max()<256 and duration.max()<16
    sizes = [N+1,16,int(tags.max())+1,int(duration.max())+1]
    x,y = fit_data(events,midnight(dates[0]),tags,duration)
    models = {}
    for mode in ("mean","din"):
        models[mode] = train(mode,seed,sizes,x,y)
        torch.save(dict(state=models[mode].state_dict(),sizes=sizes,rows=len(x)),ROOT/f"{window}_{seed}_{mode}.pt")
        print(window,seed,mode,len(x),flush=True)
    for day in dates:
        t = midnight(day)
        before = events[events.time_ms<t]
        c,pools = candidates(day,seed)
        users = c["users"]
        tab = before.groupby("user_id").tab.last().reindex(range(N),fill_value=-1).to_numpy()+1
        gt = events[events.time_ms.between(t,t+MS-1)&events.long_view.eq(1)].groupby("user_id").video_id.agg(set)
        np.testing.assert_array_equal(gt.index,users)
        truth = np.split(c["truth"],np.cumsum(c["size"])[:-1])
        assert all(set(a)==b for a,b in zip(truth,gt))
        scores = score(models,users,pools,tab,history(before,N,tags),tags,duration)
        np.savez(ROOT/f"{day}_{seed}.npz",users=users,pools=pools,truth=c["truth"],size=c["size"],**scores)
        print(day,seed,"ready",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("window",choices=WINDOWS)
    parser.add_argument("seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    run(args.window,args.seed)
