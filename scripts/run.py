"""Small, dependency-free entry point. Run from any working directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, check=True)


def report():
    """Read aggregate metrics only. No raw logs, weights or external dependencies."""
    data = json.loads((ROOT / "results/p15/final.json").read_text(encoding="utf-8"))
    print(f"{int(data['unique_users']):,} users | {int(data['requests']):,} user windows")
    print(f"{'arm':<10} {'Recall@100':>12} {'Recall@10':>12} {'NDCG@10':>12} {'ILD@10':>10}")
    for arm in data["arms"]:
        row = data["summary"][arm]
        print(f"{arm:<10} {row['r100']:12.5%} {row['r10']:12.5%} "
              f"{row['n10']:12.6f} {row['ild']:10.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["report", "prepare", "mini", "test"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mini.json")
    args = parser.parse_args()
    if args.action == "report":
        report()
    elif args.action == "test":
        run("unittest", "discover", "-s", "tests")
    elif args.action == "prepare":
        run("clipflow.data.fetch_1k")
        run("clipflow.data.prepare_1k")
    else:
        if not all((ROOT / "data" / name).is_file() for name in ("events.parquet", "items.parquet")):
            parser.error("Missing 1K inputs. Run python scripts/run.py prepare first.")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        run("experiments.kr1k.pilot", "--device", config["device"], "--seeds",
            *config["seeds"], "--epochs", config["epochs"], "--batch", config["batch"],
            "--cap", config["cap"])


if __name__ == "__main__":
    main()
