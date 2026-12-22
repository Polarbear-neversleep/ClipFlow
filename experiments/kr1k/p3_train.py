import argparse
import time
import torch
import numpy as np

from experiments.kr1k.p3_data import ROOT, TRAIN, WINDOWS, SEEDS
from experiments.kr1k.p3_models import Ranker,list_loss

MODES = ("lite","din","mean","shared","mmoe","ple","onetrans","longer","hstu",
         "no_prior","no_time","no_match","no_tower",
         "shared_noprior","mmoe_noprior","ple_noprior","onetrans_noprior","longer_noprior","hstu_noprior")
BATCH = 32
EPOCHS = 3


def newest_first(padded):
    """P3 files store the latest events chronologically, then right padding."""
    lengths = (padded[...,0]!=0).sum(1)
    idx = lengths[:,None]-1-np.arange(padded.shape[1])
    return np.where((idx>=0)[...,None],padded[np.arange(len(padded))[:,None],idx.clip(min=0)],0)


def load(days,seed):
    fields = ["users","items","history","dense","y"]
    data = {k:[] for k in fields}
    for day in days:
        with np.load(ROOT/f"day_{day}_{seed}.npz") as f:
            assert f["columns"].tolist()==["rank","tail","prior","heat","exposures","views",
                "recent","hour","growth","rate","tag_count","author_count","duration","tower","covered"]
            for k in fields:
                data[k].append(newest_first(f[k]) if k=="history" else f[k])
    return [torch.from_numpy(np.concatenate(data[k])) for k in fields]


def run(window,seed,modes):
    assert max(TRAIN[window]) < min(WINDOWS[window])
    tr = load(TRAIN[window],seed)
    val = load(WINDOWS[window],seed)
    mu = tr[3].mean((0,1))
    sd = tr[3].std((0,1)).clamp_min(.001)
    for rows in (tr,val):
        rows[3] = ((rows[3]-mu)/sd).clamp(-8,8)
    for mode in modes:
        start = time.monotonic()
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        m = Ranker(mode,len(mu))
        opt = torch.optim.AdamW(m.parameters(),lr=.002)
        prefix = ROOT/f"{window}_{seed}_{mode}"
        for epoch in range(EPOCHS):
            m.train()
            losses = []
            for idx in torch.randperm(len(tr[0]),generator=gen).split(BATCH):
                logits = m(*(a[idx] for a in tr[:-1]))
                loss = list_loss(logits,tr[-1][idx],m.mode in ("shared","mmoe","ple"))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()
                losses.append(loss.detach())
            print(window,seed,mode,epoch+1,float(torch.stack(losses).mean()),round(time.monotonic()-start,1),flush=True)
        m.eval()
        with torch.inference_mode():
            scores = torch.cat([m(*batch)[:,:,0] for batch in zip(*(a.split(BATCH) for a in val[:-1]))])
        assert torch.isfinite(scores).all()
        torch.save(dict(state=m.state_dict(),mu=mu,sd=sd),str(prefix)+".pt")
        np.savez(str(prefix)+".npz",scores=scores.numpy(),users=val[0].numpy(),
                 params=sum(p.numel() for p in m.parameters() if p.grad is not None),
                 seconds=time.monotonic()-start)
        print(prefix,"done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("window",choices=WINDOWS)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("modes",nargs="+",choices=MODES)
    a=p.parse_args()
    run(a.window,a.seed,a.modes)
