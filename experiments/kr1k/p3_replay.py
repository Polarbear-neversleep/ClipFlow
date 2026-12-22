"""Backfill only missing historical train days with unchanged P1c retrieval."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from experiments.kr1k.channels import read, build
from clipflow.retrieval.tower_variants import run, ROOT, SEEDS
from experiments.kr1k.recall_p1 import MS

EXTRA = (20220422,20220423,20220424,20220425,20220430)


def replay(day,data=None):
    if day not in EXTRA and not 20220412<=day<=20220421:
        raise ValueError("Never replace existing validation pools")
    events,items = read() if data is None else data
    au = items.author_id.fillna(-1).astype(int).to_numpy()
    tags = items.tag.fillna(-1).astype(int).to_numpy()+1
    if not Path(f"runs/ch_{day}.npz").exists():
        build(events,(au,tags),day)
    features = np.column_stack([tags,np.where(au<0,0,au%8192+1),
                  np.digitize(items.video_duration.fillna(0),[1,5000,10000,20000,30000,60000,120000])])
    up = pd.read_parquet("data/upload.parquet").set_index("video_id").upload_dt.reindex(items.index)
    mapping = {v:pd.Timestamp(str(int(v))).value//MS for v in up.dropna().unique() if v>0}
    uploads = up.map(mapping).fillna(0).to_numpy(dtype=int)
    if not all((ROOT/f"{day}_{s}_time.npz").exists() for s in SEEDS):
        run(day,events,features,uploads,["time"])


if __name__=="__main__":
    replay(int(sys.argv[1]))
