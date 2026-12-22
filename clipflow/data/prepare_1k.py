"""Build compact 1K inputs locally or on the training machine."""
import tarfile
from pathlib import Path

import pandas as pd

from clipflow.data.fetch_1k import ARCHIVE, MD5, ROOT, digest

LABELS = ["long_view", "is_click", "is_like"]
SCHEMA = {"user_id": "int32", "video_id": "int32", "date": "int32",
          "time_ms": "int64", "tab": "int16", "is_rand": "int8",
          **{k: "int8" for k in LABELS}}


def prepare():
    if digest(ARCHIVE) != MD5:
        raise ValueError("KuaiRand-1K MD5 mismatch")
    logs = []
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile():
                continue
            if name.startswith("log_") and name.endswith("_1k.csv"):
                df = pd.read_csv(tar.extractfile(member), usecols=list(SCHEMA), dtype=SCHEMA)
                if not df.is_rand.eq(int(name.startswith("log_random"))).all():
                    raise ValueError(name)
                logs.append(df)
            elif name == "video_features_basic_1k.csv":
                df = pd.read_csv(tar.extractfile(member),
                                 usecols=["video_id","author_id","tag","video_duration","upload_dt"],
                                 dtype={"tag": "string"})
                # Only intrinsic fields. Exclude full-window aggregate statistics.
                tag = df.tag.str.split(",").str[0]
                df["tag"] = pd.to_numeric(tag, errors="coerce").fillna(-1).astype("int32")
                df["video_duration"] = df.video_duration.fillna(0).clip(0, 3600000).astype("int32")
                upload = df.pop("upload_dt").str.replace("-","")
                upload = pd.to_numeric(upload, errors="coerce").fillna(0).astype("int32")
                pd.DataFrame({"video_id":df.video_id, "upload_dt":upload}).to_parquet(
                    ROOT / "upload.parquet", index=False)
                df.to_parquet(ROOT / "items.parquet", index=False, compression="zstd")
    logs = pd.concat(logs, ignore_index=True)
    counts = logs.is_rand.value_counts().to_dict()
    if counts != {0: 11713045, 1: 43028} or logs.user_id.nunique() != 1000:
        raise ValueError(counts)
    logs.to_parquet(ROOT / "events.parquet", index=False, compression="zstd")
    print(counts)


if __name__ == "__main__":
    prepare()
