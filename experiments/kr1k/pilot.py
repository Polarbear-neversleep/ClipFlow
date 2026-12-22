"""KuaiRand-1K development replay. No test-set scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from torch import nn

from experiments.kr1k.attention import LocalActivation, Dice, mlp
from clipflow.evaluation.metrics import recall_at_k, recommendation_ndcg_at_k, ndcg_at_k

LABELS = ["long_view", "is_click", "is_like"]
FIT = [20220430, 20220501, 20220502, 20220503]
DEV = [20220504, 20220505]
LENGTH = 50


def split(events, day):
    # Freeze at midnight. Same-day events, including earlier impressions,
    # cannot contribute to any prediction for this day.
    before = events[(events.date < day) & (events.is_rand == 0)]
    today = events[events.date == day]
    return before, today[today.is_rand == 0], today[today.is_rand == 1]


def history(before, users, tags):
    last = before[before.long_view == 1].groupby("user_id", sort=False).tail(LENGTH)
    pos = last.groupby("user_id", sort=False).cumcount(ascending=False).to_numpy()
    matrix = np.zeros((users, LENGTH), np.int32)
    matrix[last.user_id, pos] = tags[last.video_id]
    return matrix


def retrieval(before, today, day, author, candidates=None):
    """Popular and personalized author recall, train-seen catalog only."""
    gt = today[today.long_view == 1].groupby("user_id").video_id.agg(set)
    catalog = pd.Index(before.video_id.unique())
    positive = before[before.long_view == 1]
    recent = positive[positive.date == positive.date.max()]
    pop = recent.video_id.value_counts().sort_index().sort_values(ascending=False, kind="stable")
    popular = pop.index[:100].tolist()
    # Authors from the user's last 100 long views.
    hist = positive.groupby("user_id", sort=False).tail(100)
    prefs = pd.Series(author[hist.video_id], index=hist.user_id)
    by_author = {}
    for v in pop.index:
        a = author[v]
        if a >= 0:
            by_author.setdefault(a, []).append(v)
    scores = []
    for u, truth in gt.items():
        authors = prefs.loc[[u]].value_counts().head(20).index if u in prefs.index else []
        personal = [v for a in authors for v in by_author.get(a, [])][:50]
        mixed = list(dict.fromkeys(personal + popular))[:100]
        if candidates is not None:
            candidates.append((u, mixed, truth))
        row = {"catalog_coverage": sum(v in catalog for v in truth)/len(truth),
               "recent_positive_coverage": sum(v in pop.index for v in truth)/len(truth)}
        for name, ids in [("popular", popular), ("author_mix", mixed)]:
            row[name+"_recall100"] = recall_at_k(ids, truth, 100)
            row[name+"_ndcg10"] = recommendation_ndcg_at_k(ids, truth, 10)
        scores.append(row)
    return dict(day=day, users=len(gt), catalog=len(catalog), **pd.DataFrame(scores).mean().to_dict())


def replay_inputs(before, candidates, h, tags, duration):
    # The future surface is unknown at midnight. Use the last observed tab.
    tabs = before.groupby("user_id", sort=False).tab.last().to_dict()
    users = np.repeat([u for u, _, _ in candidates], [len(v) for _, v, _ in candidates])
    videos = np.concatenate([v for _, v, _ in candidates])
    context = np.array([tabs.get(u, -1)+1 for u in users])
    return np.column_stack((users+1, context, tags[videos], duration[videos], h[users])).astype("int32")


def replay_metrics(candidates, predictions):
    values = []
    start = 0
    for _, ids, truth in candidates:
        scores = predictions[start:start+len(ids)]
        ranked = np.array(ids)[np.argsort(-scores, kind="stable")].tolist()
        values.append((recall_at_k(ranked, truth, 10), recommendation_ndcg_at_k(ranked, truth, 10)))
        start += len(ids)
    assert start == len(predictions)
    return dict(zip(["recall10", "ndcg10"], np.mean(values, axis=0).tolist()))


def inputs(frame, h, tags, duration, seed, cap):
    if cap and len(frame) > cap:
        frame = frame.sample(n=cap, random_state=seed)
    v = frame.video_id.to_numpy()
    u = frame.user_id.to_numpy()
    x = np.column_stack((u+1, frame.tab.to_numpy()+1, tags[v], duration[v], h[u]))
    return (x.astype("int32"), frame[LABELS].to_numpy(dtype="float32"))


class Ranker(nn.Module):
    """Shared inputs and independent logits. Unified is a small attention probe."""
    def __init__(self, mode, sizes):
        super().__init__()
        self.mode = mode
        self.fields = nn.ModuleList(nn.Embedding(n, 16, padding_idx=0) for n in sizes)
        self.head = nn.Sequential(mlp(80, lambda: Dice(128)), nn.Linear(64, 3))
        if mode == "din":
            self.din = LocalActivation(16)
        elif mode == "unified":
            self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
            self.norm = nn.LayerNorm(16)

    def forward(self, x):
        fields = torch.stack([layer(x[:, i]) for i, layer in enumerate(self.fields)], 1)
        hist = self.fields[2](x[:, 4:])
        mask = x[:, 4:] != 0
        if self.mode == "din":
            pooled = self.din(fields[:, 2], hist, mask)
        elif self.mode == "unified":
            # One candidate query over context and history tokens. No OneTrans claim.
            kv = torch.cat((fields, hist), 1)
            pad = torch.cat((torch.zeros_like(x[:, :4], dtype=torch.bool), ~mask), 1)
            q = fields[:, 2:3]
            out = self.attn(q, kv, kv, key_padding_mask=pad, need_weights=False)[0]
            pooled = self.norm(q + out).squeeze(1)
        else:
            pooled = hist.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(torch.cat((fields.flatten(1), pooled), 1))


def evaluate(x, y, probs):
    stats = {"rows": len(x)}
    for j, label in enumerate(LABELS):
        z, p = y[:, j], probs[:, j]
        stats[label] = dict(rate=float(z.mean()), positives=int(z.sum()),
                            auc=float(roc_auc_score(z, p)) if len(np.unique(z)) == 2 else None,
                            logloss=float(log_loss(z, p.astype(float), labels=[0, 1])))
    # Full logged pool per user-day. Exclude users without positives.
    ranked = pd.DataFrame(dict(user=x[:,0], y=y[:,0], p=probs[:,0]))
    groups = ranked.sort_values("p", ascending=False, kind="stable").groupby("user")
    values = [ndcg_at_k(g.y.to_numpy(), 10) for _, g in groups if g.y.sum() > 0]
    stats["positive_users"] = len(values)
    ranked["rank"] = ranked.groupby("user").p.rank(method="average")
    ranked["positive_rank"] = ranked["rank"] * ranked.y
    agg = ranked.groupby("user").agg(n=("y","size"), pos=("y","sum"), r=("positive_rank","sum"))
    a = agg[(agg.pos>0) & (agg.pos<agg.n)]
    auc = (a.r - a.pos*(a.pos+1)/2) / (a.pos*(a.n-a.pos))
    stats["long_gauc"] = float(np.average(auc, weights=a.n)) if len(a) else None
    stats["logged_long_ndcg10"] = float(np.mean(values)) if values else None
    return stats


def run(args):
    events = pd.read_parquet("data/events.parquet", filters=[("date","<",20220506)])
    events = events.sort_values(["time_ms","video_id"], kind="stable")
    items = pd.read_parquet("data/items.parquet").set_index("video_id", verify_integrity=True)
    assert events.video_id.min() >= 0 and events.user_id.min() >= 0
    assert events.tab.min() >= -1 and events[LABELS].isin([0,1]).all().all()
    missing = int((~events.video_id.isin(items.index)).sum())
    items = items.reindex(pd.RangeIndex(max(items.index.max(),events.video_id.max())+1))
    tags = items.tag.fillna(-1).astype("int32").to_numpy()+2
    duration = np.digitize(items.video_duration.fillna(0), [1,5000,10000,20000,30000,60000,120000])+1
    authors = items.author_id.fillna(-1).astype("int64").to_numpy()
    users = int(events.user_id.max())+1
    sizes = [users+1, int(events.tab.max())+2, int(tags.max())+1, int(duration.max())+1]
    print("vocab", sizes, flush=True)
    if max(sizes) > 100000:
        raise ValueError("unexpected sparse IDs")
    train, dev, recalls, replay = [], {}, [], {}
    for day in FIT + DEV:
        before, standard, rand = split(events, day)
        h = history(before, users, tags)
        if day in FIT:
            train.append(inputs(standard, h, tags, duration, day, args.cap))
        else:
            pool = []
            recalls.append(retrieval(before, standard, day, authors, pool))
            replay[str(day)] = (pool, replay_inputs(before, pool, h, tags, duration))
            dev[str(day)] = inputs(standard, h, tags, duration, day, 0)
            dev["rand_"+str(day)] = inputs(rand, h, tags, duration, day, 0)
            print(recalls[-1], flush=True)
    X, Y = [np.concatenate(a) for a in zip(*train)]
    device = torch.device(args.device)
    result = dict(config=vars(args), train_rows=len(X), retrieval=recalls, runs={},
                  missing_metadata_events=missing,
                  torch=torch.__version__, device=str(device))
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print("free MiB", free//2**20, flush=True)
        if free < 2*1024**3:
            raise RuntimeError("GPU free memory below 2 GiB safety margin")
        torch.cuda.set_per_process_memory_fraction(min(0.10, (free-1024**3)/total))
    Path("runs").mkdir(exist_ok=True)
    for seed in args.seeds:
        for mode in ["mean","din","unified"]:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model = Ranker(mode, sizes).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            for _ in range(args.epochs):
                model.train()
                order = rng.permutation(len(X))
                for start in range(0, len(X)-1, args.batch):
                    ix = order[start:start+args.batch]
                    logits = model(torch.as_tensor(X[ix], device=device))
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, torch.as_tensor(Y[ix], device=device))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            model.eval()
            key = f"{mode}_{seed}"
            row = {}
            with torch.inference_mode():
                for day, (x, y) in dev.items():
                    p = np.concatenate([model(torch.as_tensor(x[i:i+args.batch], device=device))
                                        .sigmoid().cpu().numpy() for i in range(0,len(x),args.batch)])
                    row[day] = evaluate(x, y, p)
                for day, (pool, x) in replay.items():
                    scores = np.concatenate([model(torch.as_tensor(x[i:i+args.batch], device=device))
                                             [:, 0].cpu().numpy() for i in range(0,len(x),args.batch)])
                    row[day]["replay"] = replay_metrics(pool, scores)
            if device.type == "cuda":
                row["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
            print(key, [row[d]["long_view"]["auc"] for d in dev], flush=True)
            result["runs"][key] = row
            Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False))
            torch.save({"state":model.state_dict(),"sizes":sizes},f"runs/{key}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=int, default=100000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="runs/pilot.json")
    run(parser.parse_args())
