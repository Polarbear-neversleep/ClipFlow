"""Macro-average across seed/day pairs; keep randomized and standard traffic apart."""
import json
import sys
from pathlib import Path

import numpy as np

data = json.loads(Path(sys.argv[1]).read_text())
print("day users coverage recent_coverage pop_R100 mix_R100 pop_N10 mix_N10")
for r in data["retrieval"]:
    print(r["day"],r["users"], *(round(r[k],7) for k in
          ("catalog_coverage","recent_positive_coverage","popular_recall100","author_mix_recall100",
           "popular_ndcg10","author_mix_ndcg10")))
days = [str(r["day"]) for r in data["retrieval"]]
for prefix in ["","rand_"]:
    for d in days:
        row = next(iter(data["runs"].values()))[prefix+d]
        print(prefix+d, row["rows"], row["positive_users"], "positives",
              [row[k]["positives"] for k in ["long_view","is_click","is_like"]])
    print("model day long_AUC click_AUC like_AUC long_GAUC logged_N10 long_logloss [R10 N10]")
    for mode in ["mean","din","unified"]:
        for subset in [[d] for d in days]+[days]:
            values = []
            for key, run in data["runs"].items():
                if not key.startswith(mode+"_"):
                    continue
                for d in subset:
                    row = run[prefix+d]
                    metrics = [row[k]["auc"] for k in ["long_view","is_click","is_like"]]
                    metrics.extend([row["long_gauc"], row["logged_long_ndcg10"],row["long_view"]["logloss"]])
                    if not prefix:
                        metrics.extend([row["replay"]["recall10"],row["replay"]["ndcg10"]])
                    values.append(metrics)
            print(mode,subset[0] if len(subset)==1 else "avg",
                  *(round(x,7) for x in np.nanmean(np.asarray(values,dtype=float),axis=0)))
print("peak reserved MiB", max(r.get("peak_reserved_mib",0) for r in data["runs"].values()))
