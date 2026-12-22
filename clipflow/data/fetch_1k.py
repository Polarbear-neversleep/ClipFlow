"""Download official 1K archive with resumable byte ranges and verify it."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

URL = "https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz?download=1"
SIZE = 1135436720
MD5 = "6b0b9c8222d67fcd4c676218edca3f1f"
ROOT = Path("data")
ARCHIVE = ROOT / "verified.tar.gz"
BLOCK = 32 * 1024 * 1024


def fetch(offset):
    end = min(SIZE, offset + BLOCK)
    path = ROOT / f"{offset}.part"
    stream = ROOT / "KuaiRand-1K.tar.gz"
    for attempt in range(6):
        if stream.exists() and stream.stat().st_size >= end:
            return
        start = offset + (path.stat().st_size if path.exists() else 0)
        if start == end:
            return
        try:
            with requests.get(URL, headers={"Range": f"bytes={start}-{end-1}"},
                              timeout=65, stream=True) as r:
                r.raise_for_status()
                if r.headers.get("Content-Range") != f"bytes {start}-{end-1}/{SIZE}":
                    raise ValueError("unexpected byte range")
                with path.open("ab") as f:
                    for b in r.iter_content(262144):
                        f.write(b)
            if path.stat().st_size == end-offset:
                print("completed", offset, flush=True)
                return
        except requests.RequestException as exc:
            print(exc, flush=True)
            time.sleep(3 * (attempt+1))
    raise IOError(offset)


def main():
    ROOT.mkdir(exist_ok=True)
    offsets = list(range(0, SIZE, BLOCK))
    if not ARCHIVE.exists():
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch, reversed(offsets)))
        tmp = ROOT / "merged.tmp"
        with tmp.open("wb") as f:
            for start in offsets:
                n = min(BLOCK, SIZE-start)
                path = ROOT / f"{start}.part"
                if path.exists() and path.stat().st_size == n:
                    f.write(path.read_bytes())
                else:
                    with (ROOT / "KuaiRand-1K.tar.gz").open("rb") as src:
                        src.seek(start)
                        f.write(src.read(n))
        if digest(tmp) != MD5:
            raise ValueError("archive checksum")
        tmp.replace(ARCHIVE)
    print("MD5", digest(ARCHIVE))


def digest(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    main()
