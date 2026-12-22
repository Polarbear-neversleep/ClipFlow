"""Pair by user, seed and timestamp. P2 is a fixed reference, never a label."""
import json
from pathlib import Path

import numpy as np

from experiments.kr1k.p3b import CONFIG, ROOT, OUT, SEEDS, WINDOWS
from experiments.kr1k.p3_eval import orders,metrics,stats


def anchor(order,head):
    keep = order!=head[:,None]
    return np.column_stack([head,order[keep].reshape(len(order),-1)])


def diagnostic(order,base,y,new,activity):
    win = np.arange(len(order))
    hit = y[win,order[:,0]]
    hit0 = y[win,base[:,0]]
    lost = (hit0>0)&(hit==0)
    gained = (hit0==0)&(hit>0)
    pos = np.argsort(order,axis=1)
    original = np.broadcast_to(np.arange(100),order.shape)
    extra = new & (y>0)
    cuts = [0,10,30,50,90,100]
    group = np.searchsorted(np.quantile(activity,[1/3,2/3]),activity,side="left")
    return dict(gained=int(gained.sum()),lost=int(lost.sum()),
                demoted_in10=int((lost&(pos[win,base[:,0]]<10)).sum()),
                lost_by_activity=np.bincount(group[lost],minlength=3).tolist(),
                gained_by_activity=np.bincount(group[gained],minlength=3).tolist(),
                extra_before=np.histogram(original[extra],cuts)[0].tolist(),
                extra_after=np.histogram(pos[extra],cuts)[0].tolist(),
                extra_top10_origin=np.histogram(original[extra&(pos<10)],cuts)[0].tolist())


def evaluate(window,names):
    reports = {}
    samples = []
    previous = json.loads(Path("runs/handoff.json").read_text())[window]
    for seed in SEEDS:
        cache = {}
        for name in names:
            with np.load(OUT/f"{window}_{seed}_{name}.npz") as f:
                cache[name]=dict(f)
        offset=0
        for d in WINDOWS[window]:
            with np.load(ROOT/f"day_{d}_{seed}.npz") as f:
                u,y,new,size = f["users"],f["y"][:,:,0],f["new"],f["size"]
            with np.load(OUT/f"h{d}.npz") as h:
                activity = h["activity"][u]
                lengths = (h["seq"][u,:,0]>0).sum(1)
            with np.load(f"runs/p2/trees_{d}_{seed}.npz") as f:
                base = orders(f["no_rank"][2])[1]
            rankings = {"p2":base}
            end = offset+len(u)
            for name,pack in cache.items():
                np.testing.assert_array_equal(pack["users"][offset:end],u)
                order = np.argsort(-pack["scores"][offset:end],axis=1,kind="stable")
                rankings[name]=order
                rankings[name+"_anchor"]=anchor(order,base[:,0])
            offset=end
            values = {k:metrics(o,y,new,size) for k,o in rankings.items()}
            old = previous["daily"][str(d)][str(seed)]["time_blend50"]
            np.testing.assert_allclose(stats(values["p2"])[:5],[old[k] for k in
                ("recall10","ndcg10","hit1","hits10","new_to10")],atol=1e-10)
            reports.setdefault(d,{})[seed] = dict(scores={k:stats(v) for k,v in values.items()},
                diagnosis={k:diagnostic(o,base,y,new,activity) for k,o in rankings.items()
                           if k in ("both","din50","like","click")},
                users=len(u),over50=int((lengths>50).sum()),over100=int((lengths>100).sum()))
            if seed==SEEDS[0]:
                samples.append([u,values])
            else:
                old_u,v = samples[WINDOWS[window].index(d)]
                np.testing.assert_array_equal(u,old_u)
                for k in v:
                    v[k]=(v[k]+values[k])/2
    keys = list(samples[0][1])
    universe = np.unique(np.concatenate([u for u,_ in samples]))
    weights = np.random.default_rng(2026).multinomial(len(universe),np.ones(len(universe))/len(universe),size=2000)
    draws=0
    for u,rows in samples:
        w = weights[:,np.searchsorted(universe,u)]
        a=np.stack([rows[k][:,:3] for k in keys],1)
        draws += (w/w.sum(1,keepdims=True))@a.reshape(len(u),-1)/len(samples)
    draws=draws.reshape(len(draws),len(keys),3)
    means,ci={},{}
    for j,k in enumerate(keys):
        scores = np.array([stats(r[k]) for _,r in samples])
        avg=scores.mean(0)
        avg[3:]*=len(samples)
        means[k]=avg.tolist()
        ci[k]={b:np.quantile(draws[:,j]-draws[:,keys.index(b)],[.025,.975],axis=0).T.tolist()
               for b in ("p2","din50","both","long50","one50") if b in keys}
        print(window,k,*np.round(avg,7),flush=True)
    return dict(mean=means,ci=ci,daily=reports)


if __name__=="__main__":
    import sys
    keys=sys.argv[1:] or list(CONFIG)
    result = {w:evaluate(w,keys) for w in WINDOWS}
    result["fields"] = ["recall10","ndcg10","hit1","hits10","new_to10","new100"]
    Path("runs/p3b_results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
