"""
b_data.py - downloads the two untouched datasets of test B.  Uses only the standard library.

  python b_data.py --root datasets

  Movies_and_TV   Amazon Reviews 2023 (Hou et al. 2024), Hugging Face
  Google Local    Google Local Data 2021 (Li et al. 2022; Yan et al. 2022), UCSD McAuley lab, state of Alabama

Interrupted downloads resume: run the same command again.  To keep the test blind, the script prints file
sizes and field names only, never a rating.
"""

import argparse
import gzip
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HF = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/"
UCSD = ["https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/",
        "https://datarepo.eng.ucsd.edu/mcauley_group/gdrive/googlelocal/"]
FILES = [
    ("google2021/meta-Alabama.json.gz", [u + "meta-Alabama.json.gz" for u in UCSD], {"gmap_id", "name", "category"}),
    ("google2021/review-Alabama.json.gz", [u + "review-Alabama.json.gz" for u in UCSD], {"user_id", "time", "rating", "gmap_id"}),
    ("amazon2023/meta_Movies_and_TV.jsonl", [HF + "meta_categories/meta_Movies_and_TV.jsonl"], {"parent_asin", "title"}),
    ("amazon2023/Movies_and_TV.jsonl", [HF + "review_categories/Movies_and_TV.jsonl"], {"user_id", "timestamp", "rating"}),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def size_of(url):
    q = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(q, timeout=60) as r:
        return int(r.headers.get("Content-Length") or 0)


def fetch(url, part, total):
    have = part.stat().st_size if part.exists() else 0
    if total and have > total:
        part.unlink()
        have = 0
    if total and have == total:
        return
    h = {"User-Agent": "Mozilla/5.0"}
    if have:
        h["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        if have and r.status != 206:                       # server ignored the range: start over
            have = 0
        t0, start, shown = time.time(), have, 0.0
        with open(part, "ab" if have else "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                have += len(b)
                if time.time() - shown > 5:
                    shown = time.time()
                    mb = (have - start) / 1e6 / max(time.time() - t0, 1e-6)
                    pct = f"{100 * have / total:5.1f}%" if total else ""
                    print(f"\r   {have / 1e9:7.2f} GB {pct} | {mb:6.1f} MB/s   ", end="", flush=True)
        print()


def verify(path, fields):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        keys = set(json.loads(f.readline()))
        if path.suffix == ".gz":                           # reading to the end checks the archive
            while f.read(1 << 24):
                pass
    if not fields <= keys:
        raise RuntimeError(f"{path.name}: expected fields {sorted(fields - keys)} not found; it has {sorted(keys)}")
    log(f"   checked: fields {sorted(keys)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    root = Path(ap.parse_args().root)
    if not root.exists():
        raise SystemExit(f"folder not found: {root}")
    failed = []
    for rel, urls, fields in FILES:
        out = root / rel
        log(rel)
        if out.exists():
            log("   already there")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        part, done = out.with_name(out.name + ".part"), False
        for k in range(6):
            url = urls[k % len(urls)]
            try:
                total = size_of(url)
                free = shutil.disk_usage(root).free
                have = part.stat().st_size if part.exists() else 0
                log(f"   {url} | {total / 1e9:.2f} GB | free disk {free / 1e9:.0f} GB")
                if total and free < 1.05 * (total - have):
                    raise SystemExit("not enough free disk space")
                fetch(url, part, total)
                if total and part.stat().st_size != total:
                    raise OSError(f"incomplete: {part.stat().st_size} of {total} bytes")
                part.replace(out)
                verify(out, fields)
                done = True
                break
            except (OSError, urllib.error.URLError) as e:
                log(f"   attempt {k + 1} failed: {e}")
                time.sleep(5)
        if not done:
            failed.append(rel)
    log("DOWNLOAD OK" if not failed else f"NOT COMPLETE: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
