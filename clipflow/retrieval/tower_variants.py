"""P1c: rolling CPU ablations. Same daily batches and checkpoints per variant."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from experiments.kr1k.channels import DATES, MS, N, midnight, read
from clipflow.retrieval.tower import SEEDS, TwoTower, user_features

MODES = ("base","time","random","hard","attention","combined")
ROOT = Path("runs/p1c")


def dynamic(log, cutoff, uploads):
    # Every feature frozen at query midnight, including for negative examples.
    window = log[(log.time_ms<cutoff)&(log.time_ms>=cutoff-MS)]
    def counts(df):
        return np.bincount(df.video_id,minlength=len(uploads)).astype("float32")
    pos = window[window.long_view==1]
    views = counts(pos)
    recent = counts(pos[pos.time_ms>=cutoff-MS//4])
    exposure = counts(window)
    age = cutoff//MS - uploads + 1  # local midnight UTC+8 falls on the previous UTC day
    valid = (uploads>0)&(age>0)
    age = np.where(valid,np.log1p(np.clip(age,0,365))/6,0)
    return np.column_stack([np.log1p(views),np.log1p(exposure),np.log1p(recent),
            np.log1p(recent)-np.log1p((views-recent)/3),age,valid]).astype("float32")


def negatives(daylog, samples, heat, seed):
    # Same-user, same-day observed non-long-views. Exclude all positives for that user-day.
    pairs = daylog.groupby(["user_id","video_id"],sort=False).long_view.max().reset_index()
    pool = pairs[pairs.long_view==0].groupby("user_id").video_id.agg(list)
    rng = np.random.default_rng(seed)
    out = np.full((len(samples),2),-1,dtype=np.int64)
    for u,ix in samples.groupby("user_id").indices.items():
        options = np.asarray(pool.get(u,[]),int)
        if len(options):
            # Hard: highest previous-day long-view count among eight uniform draws.
            draws = rng.choice(options,(len(ix),8))
            out[ix,0] = draws[:,0]
            out[ix,1] = draws[np.arange(len(ix)),heat[draws].argmax(1)]
    return out


def history_tags(past, feats):
    tail = past.groupby("user_id",sort=False).tail(50)
    seq = np.zeros((N,50),np.int64)
    positions = tail.groupby("user_id",sort=False).cumcount(ascending=False)
    seq[tail.user_id,positions] = feats[tail.video_id,0]+1
    return torch.from_numpy(seq)


class Variant(TwoTower):
    def __init__(self,mode):
        super().__init__()
        self.use_time = mode in ("time","combined","time_attention")
        self.use_seq = mode in ("attention","combined","time_attention")
        self.negative = {"random":2,"hard":3,"combined":3}.get(mode)
        # Initialize in the same order for every run, including inactive branches.
        self.trend = nn.Linear(6,32,bias=False)
        self.position = nn.Embedding(50,16)
        self.hist_tag = nn.Embedding(129,16,padding_idx=0)
        self.attn = nn.Linear(24,16)
        self.residual = nn.Linear(16,32,bias=False)

    def encode_user(self,u,h,seq):
        user = self.user(u)
        out = self.left(torch.cat([user,h],1))
        if self.use_seq:
            hist = self.hist_tag(seq)
            keys = hist + self.position.weight
            logits = (keys*self.attn(user).unsqueeze(1)).sum(-1)/4
            weights = logits.masked_fill(seq==0,-1e8).softmax(1)*(seq!=0)
            out = out+self.residual((weights.unsqueeze(-1)*hist).sum(1))
        return F.normalize(out,dim=1)

    def encode_item(self,x,dyn):
        tag,au,dur = x.unbind(1)
        z = self.right(torch.cat([self.tag(tag),self.author(au),self.length(dur)],1))
        if self.use_time:
            z = z+self.trend(dyn)
        return F.normalize(z,dim=1)


def fit(mode,seed,cache,x):
    torch.manual_seed(seed)
    model = Variant(mode)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(2):
        batches = [(d,idx) for d,(_,_,_,rows) in enumerate(cache[:3])
                   for idx in torch.randperm(len(rows),generator=gen).split(512)]
        total = []
        for j in torch.randperm(len(batches),generator=gen).tolist():
            d,idx = batches[j]
            h,seq,dyn,rows = cache[d]
            batch = rows[idx]
            u,v = batch[:,:2].T
            q = model.encode_user(u,h[u],seq[u])
            key = model.encode_item(x[v],dyn[v])
            bad = (u[:,None]==u)|(v[:,None]==v)
            bad.fill_diagonal_(False)
            scores = q@key.T/.1
            loss = F.cross_entropy(scores.masked_fill(bad,-1e8),torch.arange(len(v)))
            if model.negative is not None:
                n = batch[:,model.negative]
                good = n>=0
                neg = model.encode_item(x[n[good]],dyn[n[good]])
                diff = (q[good]*(neg-key[good])).sum(1)/.1
                loss = loss + .5*F.softplus(diff).sum()/len(v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total.append(loss.detach())
        losses.append(float(torch.stack(total).mean()))
    return model.eval(), losses


def run(day,events,features,uploads,modes):
    now = midnight(day)
    before = events[events.time_ms<now]
    cache = []
    x = torch.as_tensor(features)
    audit = []
    for k in range(4):
        t = now-(3-k)*MS
        past = before[(before.time_ms<t)&(before.long_view==1)]
        dyn = dynamic(before,t,uploads)
        rows = None
        if k<3:
            sub = before[before.time_ms.between(t,t+MS-1)]
            pos = sub[sub.long_view==1].sample(n=50000,random_state=t//MS)
            neg = negatives(sub,pos,dyn[:,0],t//MS)
            valid = neg[:,0]>=0
            audit.append(dict(pairs=int(valid.sum()),changed=int((neg[:,0]!=neg[:,1]).sum()),
                              mean_log_views=dyn[neg[valid],0].mean(0).tolist()))
            rows = torch.tensor(np.column_stack([pos.user_id,pos.video_id,neg]),dtype=torch.long)
        cache.append((user_features(past,features),history_tags(past,features),torch.from_numpy(dyn),rows))
    with np.load(f"runs/ch_{day}.npz") as c:
        users,fast = c["users"],c["fast"]
    catalog = np.unique(before.loc[before.time_ms>=now-MS,"video_id"])
    watched = past.groupby("user_id").video_id.agg(list)
    blocked = []
    for u in users:
        ids = np.array(watched.get(u,[]),int)
        ix = np.searchsorted(catalog,ids)
        ok = ix<len(catalog)
        blocked.append(ix[ok][catalog[ix[ok]]==ids[ok]])
    ROOT.mkdir(exist_ok=True,parents=True)
    audit_path = ROOT/f"audit_{day}.json"
    if audit_path.exists():
        assert json.loads(audit_path.read_text()) == audit
    else:
        audit_path.write_text(json.dumps(audit))
    h,seq,dyn,_ = cache[-1]
    for seed in SEEDS:
        for mode in modes:
            dest = ROOT/f"{day}_{seed}_{mode}"
            model,loss = fit(mode,seed,cache,x)
            with torch.inference_mode():
                q = model.encode_user(torch.tensor(users),h[users],seq[users])
                logits = q@model.encode_item(x[fast],dyn[fast]).T/.1
                keys = model.encode_item(x[catalog],dyn[catalog])
                ranked = []
                for start in range(0,len(q),32):
                    sim = q[start:start+32]@keys.T
                    for i in range(len(sim)):
                        sim[i,blocked[start+i]] = -torch.inf
                    ranked.append(catalog[sim.topk(100,1).indices.numpy()])
            torch.save(model.state_dict(),str(dest)+".pt")
            np.savez(str(dest)+".npz",logits=logits.numpy(),users=users,fast=fast,
                     top=np.concatenate(ranked),loss=loss)
            print(day,seed,mode,loss,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days",type=int,nargs="+",choices=DATES,default=DATES)
    parser.add_argument("--modes",nargs="+",choices=MODES+("time_attention",),default=MODES)
    args = parser.parse_args()
    events,items = read()
    au = items.author_id.fillna(-1).astype(int).to_numpy()
    features = np.column_stack([items.tag.fillna(-1).astype(int)+1,
              np.where(au<0,0,au%8192+1),np.digitize(items.video_duration.fillna(0),[1,5000,10000,20000,30000,60000,120000])])
    up = pd.read_parquet("data/upload.parquet").set_index("video_id").upload_dt.reindex(items.index)
    # Map unique dates once, never select candidates using this table.
    mapping = {v:pd.Timestamp(str(int(v))).value//MS for v in up.dropna().unique() if v>0}
    uploads = up.map(mapping).fillna(0).to_numpy(dtype=int)
    for day in args.days:
        run(day,events,features,uploads,args.modes)
