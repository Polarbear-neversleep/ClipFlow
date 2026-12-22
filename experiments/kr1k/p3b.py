"""P3b. Factorial auxiliary objectives and controlled context extension."""
import argparse
import time

import numpy as np
import torch
from torch import nn

from experiments.kr1k.channels import read, midnight
from experiments.kr1k.p3_data import ROOT, DAYS, TRAIN, WINDOWS, SEEDS
from experiments.kr1k.p3_train import load, Ranker, BATCH, EPOCHS, newest_first

OUT = ROOT / "b"
CONFIG = {"click":("shared_noprior",50,.2,0.), "like":("shared_noprior",50,0.,.1)}
for name,mode in [("din","no_prior"),("one","onetrans_noprior"),("long","longer_noprior")]:
    for length in (50,100,200):
        CONFIG[f"{name}{length}"] = (mode,length,0.,0.)
CONFIG["both"] = ("shared_noprior",50,.2,.1)
CONFIG["hstu50"] = ("hstu_noprior",50,0.,0.)


def build(days=DAYS,data=None):
    OUT.mkdir(parents=True,exist_ok=True)
    events,items = read() if data is None else data
    hist = events[events.long_view==1]
    tags = items.tag.fillna(-1).astype("int32").to_numpy()+2
    bucket = np.digitize(items.video_duration.fillna(0),[1,5000,10000,20000,30000,60000,120000])+1
    for d in days:
        t = midnight(d)
        past = hist[hist.time_ms<t]
        assert past.time_ms.max()<t
        tail = past.groupby("user_id",sort=False).tail(200)
        seq = np.zeros((1000,200,2),np.int32)
        pos = tail.groupby("user_id",sort=False).cumcount(ascending=False)
        seq[tail.user_id,pos,0] = tags[tail.video_id]
        seq[tail.user_id,pos,1] = bucket[tail.video_id]
        prev = hist[hist.time_ms.between(t-7*86400000,t-1)].groupby("user_id").size()
        activity = prev.reindex(range(1000),fill_value=0).to_numpy()
        for s in SEEDS:
            with np.load(ROOT/f"day_{d}_{s}.npz") as f:
                np.testing.assert_array_equal(seq[f["users"],:50],newest_first(f["history"]))
        np.savez(OUT/f"h{d}.npz",seq=seq,activity=activity)
        print(d,"last 50 verified",flush=True)


def criterion(logits,y,wc,wl):
    mass = y.sum(1)
    ce = -(y*logits.log_softmax(1)).sum(1)/mass.clamp_min(1)
    losses = ce.sum(0)/(mass>0).sum(0).clamp_min(1)
    return losses[0]+(wc*losses[1]+wl*losses[2])


def position_extension(m,seed):
    # Grow the table AFTER initializing all layers. The common 50 rows remain identical.
    if not hasattr(m,"unified") or not hasattr(m.unified,"position"):
        return
    old = m.unified.position.weight.detach()
    gen = torch.Generator().manual_seed(seed+617)
    more = torch.randn((150,old.shape[1]),generator=gen)
    m.unified.position = nn.Embedding.from_pretrained(torch.cat([old,more]),freeze=False)


def rows(days,seed):
    pack = load(days,seed)
    stacks = []
    for d in days:
        with np.load(ROOT/f"day_{d}_{seed}.npz") as f,np.load(OUT/f"h{d}.npz") as h:
            stacks.append(h["seq"][f["users"]])
    pack[2] = torch.from_numpy(np.concatenate(stacks))
    return pack


def run(window,seed,names):
    tr,val = [rows(ds,seed) for ds in (TRAIN[window],WINDOWS[window])]
    mu = tr[3].mean((0,1))
    sd = tr[3].std((0,1)).clamp_min(.001)
    for pack in (tr,val):
        pack[3] = ((pack[3]-mu)/sd).clamp(-8,8)
    for name in names:
        mode,n,wc,wl = CONFIG[name]
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        model = Ranker(mode,len(mu))
        position_extension(model,seed)
        if hasattr(model,"unified") and hasattr(model.unified,"position"):
            model.unified.position = nn.Embedding.from_pretrained(
                model.unified.position.weight.detach()[:n].clone(),freeze=False)
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        start = time.monotonic()
        for epoch in range(EPOCHS):
            model.train()
            for ix in torch.randperm(len(tr[0]),generator=gen).split(BATCH):
                logits = model(tr[0][ix],tr[1][ix],tr[2][ix,:n],tr[3][ix])
                loss = criterion(logits,tr[-1][ix],wc,wl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
            print(window,seed,name,epoch+1,round(time.monotonic()-start,1),flush=True)
        model.eval()
        with torch.inference_mode():
            scores = torch.cat([model(u,i,h[:,:n],x)[:,:,0] for u,i,h,x in
                                zip(*(a.split(BATCH) for a in val[:-1]))])
        assert torch.isfinite(scores).all()
        prefix = OUT/f"{window}_{seed}_{name}"
        torch.save(dict(state=model.state_dict(),mu=mu,sd=sd),str(prefix)+".pt")
        np.savez(str(prefix)+".npz",scores=scores.numpy(),users=val[0].numpy(),
                 seconds=time.monotonic()-start)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("window",choices=["prepare",*WINDOWS])
    parser.add_argument("seed",type=int,nargs="?",choices=SEEDS)
    parser.add_argument("names",nargs="*")
    a=parser.parse_args()
    if a.window=="prepare":
        build()
    else:
        run(a.window,a.seed,a.names or list(CONFIG))
