"""
build_protocols.py
==================
Phase 1 of the H1 diagnostic: build FS1, SFP and SFK for each dataset from one
cleaned raw log and one set of time boundaries, write manifests, and run the
leakage checks L1, L9, L10, L11 and L13.  Nothing here trains a model or reads
a label for any decision.  Legacy files in processed/<ds>/ are only READ (for L9
and boundary drift); nothing legacy is overwritten.

Usage (inside the activated venv, from the repository root):
  python build_protocols.py --datasets ml-100k
  python build_protocols.py --datasets ml-100k ml-1m amazon_video_games

Output (per dataset):
  processed/<ds>/raw/        raw_clean.parquet, heldout_users.parquet, heldout_items.parquet,
                             items.parquet, user_map.parquet, item_map.parquet,
                             boundaries.json, entity_strata.parquet
  processed/<ds>/protocols/<FS1|SFP|SFK>/
                             interactions.parquet, populations.parquet, removed_rows.parquet,
                             population_counts.csv, manifest.json
  processed/<ds>/protocols/  checks.json, summary.csv
Exit code 1 if any check fails.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import leakage_checks as LC
from manifest import (code_hashes, hash_file, hash_ids, hash_rows, make_manifest,
                      population_counts, validate, write_json)
from prepare_data import DATASETS
from protocol import (VERSION_INFO, VERSIONS, assign_window, build_raw, build_version,
                      compute_cores, raw_history, time_boundaries)

HERE = Path(__file__).resolve().parent
CODE_FILES = [HERE / f for f in ("protocol.py", "build_protocols.py", "manifest.py",
                                 "leakage_checks.py", "prepare_data.py")]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def raw_file_hashes(cfg, root, skip):
    if skip:
        return {"skipped": True}
    if cfg["kind"] == "amazon":
        files = [root / cfg["review"], root / cfg["meta"]]
    elif cfg["kind"] == "ml100k":
        files = [root / cfg["path"] / "u.data", root / cfg["path"] / "u.item"]
    else:
        files = [root / cfg["path"] / "ratings.dat", root / cfg["path"] / "movies.dat"]
    return {f.name: hash_file(f) for f in files if f.exists()}


def legacy_drift(legacy_dir, b):
    p = legacy_dir / "interactions_warm.parquet"
    if not p.exists():
        return {"available": False}
    w = pd.read_parquet(p, columns=["user", "item", "ts", "split_A_o70"])
    w = w.sort_values(["ts", "user", "item"], kind="mergesort")
    tr = w[w["split_A_o70"] == "train"]["ts"]
    va = w[w["split_A_o70"] == "val"]["ts"].to_numpy()
    legacy = dict(t_val=int(tr.max()), t_valB=int(va[len(va) // 2 - 1]), t_test=int(va.max()))
    day = 86400.0
    return dict(available=True, legacy=legacy,
                difference_days={k: round((b[k] - v) / day, 3) for k, v in legacy.items()},
                note="legacy boundaries were positional quantiles of the filtered warm pool")


def process(name, root, processed, seed, k_override, skip_file_hash):
    t0 = time.time()
    cfg = DATASETS[name]
    k = cfg["core"] if k_override is None else k_override
    legacy_dir = processed / name
    log(f"=== {name}  (p-core k = {k}) ===")

    R = build_raw(name, root, seed)
    raw = R["raw"]
    b = time_boundaries(raw)
    raw["window"] = assign_window(raw["ts"].to_numpy(), b)
    log(f"   raw: {len(raw):,} rows | boundaries {b}")

    W = raw[raw["heldout"] == ""].reset_index(drop=True)
    cores, strata = compute_cores(W, k)
    rawhist = raw_history(raw, b)
    log(f"   warm pool W: {len(W):,} rows | core(T) {len(cores['T']['rows']):,} | core(W) {len(cores['W']['rows']):,}")

    versions = {}
    for v in VERSIONS:
        versions[v] = build_version(v, W, cores, strata, rawhist, k)
        x = versions[v]["interactions"]
        log(f"   {v}: " + " | ".join(f"{w} {int((x['window'] == w).sum()):,}" for w in ("train", "valA", "valB", "test")))

    # ---------------- checks ----------------
    checks = [
        LC.check_L1(versions, b),
        LC.check_L9(raw, legacy_dir),
        LC.check_L10(versions),
        LC.check_L11(W, cores, versions, k),
        LC.check_L13(versions, k),
    ]

    # ---------------- write raw stage ----------------
    rdir = processed / name / "raw"
    rdir.mkdir(parents=True, exist_ok=True)
    raw[["row_id", "user", "item", "rating", "ts", "heldout", "window"]].to_parquet(rdir / "raw_clean.parquet", index=False)
    pd.DataFrame({"user": R["heldout_users"]}).to_parquet(rdir / "heldout_users.parquet", index=False)
    pd.DataFrame({"item": R["heldout_items"]}).to_parquet(rdir / "heldout_items.parquet", index=False)
    R["items"].to_parquet(rdir / "items.parquet", index=False)
    R["user_map"].to_parquet(rdir / "user_map.parquet", index=False)
    R["item_map"].to_parquet(rdir / "item_map.parquet", index=False)
    es = pd.concat([strata["user"].assign(type="user"), strata["item"].assign(type="item")], ignore_index=True)
    es.to_parquet(rdir / "entity_strata.parquet", index=False)
    write_json(dict(boundaries=b, quantiles={"t_val": 0.70, "t_valB": 0.775, "t_test": 0.85},
                    tie_rule="ts <= t -> earlier window", t_k="t_val for every model in this study"),
               rdir / "boundaries.json")

    raw_info = dict(
        source_files_sha256=raw_file_hashes(cfg, root, skip_file_hash),
        clean_rows=int(len(raw)), clean_users=int(raw["user"].nunique()), clean_items=int(raw["item"].nunique()),
        clean_rows_sha256=hash_rows(raw), warm_pool_rows=int(len(W)),
    )
    heldout = dict(**R["heldout_rule"],
                   users=int(len(R["heldout_users"])), items=int(len(R["heldout_items"])),
                   users_sha256=hash_ids(R["heldout_users"]), items_sha256=hash_ids(R["heldout_items"]),
                   cold_user_rows=int((raw["heldout"] == "cold_user").sum()),
                   cold_item_rows=int((raw["heldout"] == "cold_item").sum()),
                   equal_to_legacy=next(c for c in checks if c["check"].startswith("L9"))["status"])
    drift = legacy_drift(legacy_dir, b)
    code = code_hashes(CODE_FILES)

    # ---------------- write versions ----------------
    pdir = processed / name / "protocols"
    summary = []
    for v, ver in versions.items():
        vdir = pdir / v
        vdir.mkdir(parents=True, exist_ok=True)
        ver["interactions"].to_parquet(vdir / "interactions.parquet", index=False)
        ver["populations"].to_parquet(vdir / "populations.parquet", index=False)
        ver["removed"].to_parquet(vdir / "removed_rows.parquet", index=False)
        pc = population_counts(ver["interactions"])
        pc.to_csv(vdir / "population_counts.csv", index=False)
        m = make_manifest(dataset=name, version=v, version_info=VERSION_INFO[v], k=k, seed=seed,
                          raw_info=raw_info, boundaries=b, drift=drift, heldout=heldout, ver=ver, code=code)
        write_json(m, vdir / "manifest.json")
        ok, _ = validate(vdir)
        if not ok:
            checks.append(dict(check=f"manifest lock {v}", status="fail", detail="test hash mismatch after write"))
        x = ver["interactions"]
        for (w, s), n in x.groupby(["window", "stratum"]).size().items():
            summary.append(dict(version=v, window=w, stratum=int(s), rows=int(n)))
    pd.DataFrame(summary).pivot_table(index=["window", "stratum"], columns="version", values="rows",
                                      fill_value=0).to_csv(pdir / "summary.csv")
    write_json(dict(dataset=name, k=k, checks=checks), pdir / "checks.json")

    failed = [c["check"] for c in checks if c["status"] == "fail"]
    for c in checks:
        log(f"   [{c['status'].upper():>14}] {c['check']}")
    log(f"   saved to {pdir}  ({time.time() - t0:.0f}s)")
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--datasets", nargs="+", default=["ml-100k", "ml-1m", "amazon_video_games"],
                    choices=list(DATASETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=None, help="override the dataset p-core (default: DATASETS[ds]['core'])")
    ap.add_argument("--skip-file-hash", action="store_true", help="do not hash the raw source files")
    a = ap.parse_args()

    root, processed = Path(a.root), Path(a.processed)
    any_fail = False
    for name in a.datasets:
        failed = process(name, root, processed, a.seed, a.k, a.skip_file_hash)
        if failed:
            any_fail = True
            log(f"   STOP: failed checks for {name}: {failed}")
    if any_fail:
        sys.exit(1)
    log("all checks passed")


if __name__ == "__main__":
    main()
