"""CPU two-tower exploratory retriever, retrained from scratch for each midnight."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.kr1k.channels import read, midnight, MS, DATES, N

SEEDS = (42,2026)


class TwoTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.user = nn.Embedding(N,24)
        self.tag = nn.Embedding(128,16)
        self.author = nn.Embedding(8193,12,padding_idx=0)
        self.length = nn.Embedding(9,4)
        self.left = nn.Sequential(nn.Linear(24+128+8,64),nn.ReLU(),nn.Linear(64,32))
        self.right = nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,32))

    def query(self, u, h):
        return F.normalize(self.left(torch.cat([self.user(u),h],1)),dim=1)

    def item(self, features):
        tag,author,duration = features.unbind(1)
        return F.normalize(self.right(torch.cat([self.tag(tag),self.author(author),self.length(duration)],1)),dim=1)


def user_features(history, features):
    last = history.groupby("user_id",sort=False).tail(100)
    ids = last.user_id.to_numpy()
    v = features[last.video_id]
    dist = np.zeros((N,136),np.float32)
    np.add.at(dist,(ids,v[:,0]),1)
    np.add.at(dist,(ids,v[:,2]+128),1)
    return torch.tensor(np.sqrt(dist/100))


def train(rows, context, features, seed):
    torch.manual_seed(seed)
    model = TwoTower()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    losses = []
    for epoch in range(2):
        total = []
        for block in torch.randperm(len(rows)).split(512):
            if len(block)<2:
                continue
            d,u,v = rows[block].unbind(1)
            q = model.query(u,context[d,u])
            key = model.item(features[v])
            logits = (q@key.T)/.1
            # Same user or same positive item must never act as a negative.
            bad = (u[:,None]==u)|(v[:,None]==v)
            bad.fill_diagonal_(False)
            loss = F.cross_entropy(logits.masked_fill(bad,-1e8),torch.arange(len(v)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total.append(loss.detach())
        losses.append(float(torch.stack(total).mean()))
    return model.eval(), losses


def run(day, events, feats, tensor):
    now = midnight(day)
    positive = events[(events.time_ms<now)&(events.long_view==1)]
    contexts, rows = [],[]
    for d in range(4):
        t = now-(3-d)*MS
        contexts.append(user_features(positive[positive.time_ms<t],feats))
        if d<3:
            sub = positive[positive.time_ms.between(t,t+MS-1)]
            sub = sub.sample(n=min(len(sub),50000),random_state=t//MS)
            rows.append(np.column_stack((np.full(len(sub),d),sub.user_id,sub.video_id)))
    rows = torch.tensor(np.concatenate(rows),dtype=torch.long)
    context = torch.stack(contexts)
    # Exact search over previous 24h exposure IDs, including videos with no long view.
    v = np.unique(events.loc[events.time_ms.between(now-MS,now-1),"video_id"])
    history = positive.groupby("user_id").video_id.agg(set)
    with np.load(f"runs/ch_{day}.npz") as cache:
        users = cache["users"]
        fast = cache["fast"]
    first_seen = np.unique(positive.video_id)
    for seed in SEEDS:
        model, loss = train(rows,context,tensor,seed)
        ranked = []
        with torch.inference_mode():
            q = model.query(torch.as_tensor(users),context[-1,users])
            scores = (q@model.item(tensor[fast]).T)/.1
            keys = model.item(tensor[v])
            for start in range(0,len(q),32):
                sim = q[start:start+32]@keys.T
                for j,u in enumerate(users[start:start+32]):
                    seen = np.array(list(history.get(u,[])),int)
                    ix = np.searchsorted(v,seen)
                    ix = ix[ix<len(v)]
                    ix = ix[np.isin(v[ix],seen)]
                    sim[j,ix] = -torch.inf
                ranked.append(v[torch.topk(sim,100,dim=1).indices.numpy()])
        top = np.concatenate(ranked)
        np.savez(f"runs/tower_{day}_{seed}.npz",users=users,fast=fast,top=top,
                 logits=scores.numpy(),loss=loss,catalog=len(v),
                 no_long_view=~np.isin(top,first_seen))
        torch.save(model.state_dict(),f"runs/tower_{day}_{seed}.pt")
        print(day,seed,loss,len(v),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days",type=int,nargs="+",choices=DATES,default=DATES)
    days = parser.parse_args().days
    if any(not Path(f"runs/ch_{day}.npz").is_file() for day in days):
        raise RuntimeError("Finish channels.py before starting tower.py")
    events, items = read()
    author = items.author_id.fillna(-1).astype(int).to_numpy()
    feats = np.column_stack([items.tag.fillna(-1).astype(int)+1,
                            np.where(author<0,0,author%8192+1),
                            np.digitize(items.video_duration.fillna(0),[1,5000,10000,20000,30000,60000,120000])])
    tensor = torch.tensor(feats)
    for day in days:
        run(day,events,feats,tensor)
