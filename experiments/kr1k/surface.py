"""Check whether changes survive comparison within the dominant random tab."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.kr1k.pilot import DEV, Ranker, history, split, inputs, evaluate

def main():
    device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2*1024**3 else "cpu"
    print("inference device", device)
    events = pd.read_parquet("data/events.parquet", filters=[("date","<",20220506)])
    events = events.sort_values(["time_ms","video_id"], kind="stable")
    items = pd.read_parquet("data/items.parquet").set_index("video_id", verify_integrity=True)
    items = items.reindex(pd.RangeIndex(max(items.index.max(),events.video_id.max())+1))
    tags = items.tag.fillna(-1).astype("int32").to_numpy()+2
    duration = np.digitize(items.video_duration.fillna(0), [1,5000,10000,20000,30000,60000,120000])+1
    users = int(events.user_id.max())+1
    rows = {}
    for day in DEV:
        before, standard, rand = split(events, day)
        h = history(before, users, tags)
        for source, df in [("standard",standard), ("rand",rand)]:
            frame = df[df.tab == 1]
            x,y = inputs(frame, h, tags, duration, day, 0)
            key = f"{day}_{source}"
            row = dict(total=len(df), tab1=len(frame), unique_users=int(frame.user_id.nunique()),
                       unique_videos=int(frame.video_id.nunique()), models={})
            for run in json.loads(Path("runs/pilot.json").read_text())["runs"]:
                ckpt = torch.load(f"runs/{run}.pt",map_location="cpu",weights_only=True)
                m = Ranker(run.split("_")[0],ckpt["sizes"])
                m.load_state_dict(ckpt["state"])
                m.to(device).eval()
                with torch.inference_mode():
                    p = np.concatenate([m(torch.as_tensor(x[i:i+1024],device=device)).sigmoid().cpu().numpy()
                                        for i in range(0,len(x),1024)])
                row["models"][run] = evaluate(x,y,p)
            rows[key] = row
            print(key, len(frame), [round(v["long_view"]["auc"],5) for v in row["models"].values()])
    Path("runs/surface.json").write_text(json.dumps(rows, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
