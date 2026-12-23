"""
manifest.py
===========
Manifest construction and validation for the H1 protocols.

A manifest records, for one protocol version, everything needed to rebuild and
audit it: raw-data hashes, boundaries, filter settings, seeds, counts per window
and per population, removed rows by reason, cold diagnostics, the time
distribution of every window, and locks (hashes) of the untouched test sets.
"""

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# hashing
# ----------------------------------------------------------------------------
def hash_ids(ids):
    """SHA-256 of a sorted int64 id array (order independent)."""
    a = np.ascontiguousarray(np.sort(np.asarray(ids, dtype=np.int64)))
    return hashlib.sha256(a.tobytes()).hexdigest()


def hash_rows(df, cols=("user", "item", "ts")):
    """SHA-256 of a set of rows given by integer columns (order independent)."""
    a = np.column_stack([df[c].to_numpy(dtype=np.int64) for c in cols])
    a = a[np.lexsort(a.T[::-1])]
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def hash_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def code_hashes(paths):
    return {Path(p).name: hash_file(p) for p in paths if Path(p).exists()}


# ----------------------------------------------------------------------------
# descriptive blocks
# ----------------------------------------------------------------------------
def _iso(ts):
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def describe_rows(df):
    if len(df) == 0:
        return dict(rows=0, users=0, items=0)
    ts = df["ts"].to_numpy(dtype=np.int64)
    months = pd.to_datetime(ts, unit="s").strftime("%Y-%m")
    per_month = pd.Series(months).value_counts().sort_index()
    q = np.quantile(ts, [0, 0.25, 0.5, 0.75, 1.0], method="inverted_cdf")
    return dict(
        rows=int(len(df)),
        users=int(df["user"].nunique()),
        items=int(df["item"].nunique()),
        mean_rating=round(float(df["rating"].mean()), 4),
        ts_quantiles=[_iso(x) for x in q],
        rows_per_month={k: int(v) for k, v in per_month.items()},
    )


def population_counts(inter):
    """Counts per window x stratum x cold flags (rows, users, items)."""
    keys = ["window", "stratum", "protocol_cold_u", "protocol_cold_i", "raw_cold_u", "raw_cold_i"]
    g = inter.groupby(keys, observed=True)
    out = g.agg(rows=("row_id", "size"), users=("user", "nunique"), items=("item", "nunique"))
    out = out.reset_index()
    for c in keys[2:]:
        out[c] = out[c].astype(bool)
    return out


def cold_diagnostics(inter):
    out = {}
    for w in ("valA", "valB", "test"):
        d = inter[inter["window"] == w]
        if len(d) == 0:
            continue
        pu, pi = d["protocol_cold_u"].to_numpy(), d["protocol_cold_i"].to_numpy()
        ru, ri = d["raw_cold_u"].to_numpy(), d["raw_cold_i"].to_numpy()
        out[w] = dict(
            rows=int(len(d)),
            protocol_cold_target_rate=round(float((pu | pi).mean()), 6),
            protocol_cold_user_rows=int(pu.sum()), protocol_cold_item_rows=int(pi.sum()),
            protocol_joint_rows=int((pu & pi).sum()),
            raw_cold_user_rows=int(ru.sum()), raw_cold_item_rows=int(ri.sum()),
            protocol_only_cold_user_rows=int((pu & ~ru).sum()),
            protocol_only_cold_item_rows=int((pi & ~ri).sum()),
            cnat_user_rows=int(d["cnat_u"].sum()), cnat_item_rows=int(d["cnat_i"].sum()),
            rows_by_stratum={int(s): int(n) for s, n in d["stratum"].value_counts().sort_index().items()},
        )
    return out


def entity_strata_counts(populations):
    out = {}
    for key in ("user", "item"):
        p = populations[populations["type"] == key]
        e1 = p[p["stratum"] == 1]
        out[key] = dict(
            E0=int((p["stratum"] == 0).sum()), E1=int(len(e1)), E2=int((p["stratum"] == 2).sum()),
            E1_supported_by_val=int((e1["e1_channel"] == "val").sum()),
            E1_supported_by_test_only=int((e1["e1_channel"] == "test").sum()),
            raw_cold_at_t_val=int(p["raw_cold"].sum()),
            in_version=int(p["in_version"].sum()), in_train=int(p["in_train"].sum()),
        )
    return out


# ----------------------------------------------------------------------------
# manifest
# ----------------------------------------------------------------------------
def make_manifest(*, dataset, version, version_info, k, seed, raw_info, boundaries, drift,
                  heldout, ver, code):
    inter, removed = ver["interactions"], ver["removed"]
    windows = {w: describe_rows(inter[inter["window"] == w]) for w in ("train", "valA", "valB", "test")}
    rem = removed.groupby(["window", "reason"]).size()
    test = inter[inter["window"] == "test"]
    return dict(
        dataset=dataset,
        version=version,
        created_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        phase="dev",
        code_sha256=code,
        raw=raw_info,
        boundaries=dict(**{k_: v for k_, v in boundaries.items()},
                        iso={k_: _iso(v) for k_, v in boundaries.items()},
                        tie_rule="an event with ts <= t belongs to the window that ends at t",
                        quantiles_of="cleaned raw log, all rows (held-out included)",
                        drift_vs_legacy=drift),
        filter=dict(family="iterative p-core (event counts, users and items)", p=int(k),
                    **version_info),
        seeds=dict(heldout_selection=int(seed), cold_dev_test_split=42),
        heldout=heldout,
        windows=windows,
        removed=dict(total=int(len(removed)),
                     by_window_reason={f"{w}|{r}": int(n) for (w, r), n in rem.items()}),
        entity_strata=entity_strata_counts(ver["populations"]),
        cold=cold_diagnostics(inter),
        fitted_train_core_violation=ver["violation"],
        locks=dict(test_row_ids_sha256=hash_ids(test["row_id"]),
                   test_rows=int(len(test)),
                   note="Test rows are never predicted or read in the dev phase."),
        touched_by=dict(train="base_fit", valA="none_yet", valB="none_yet", test="none"),
        files=dict(interactions="interactions.parquet", populations="populations.parquet",
                   removed="removed_rows.parquet", population_counts="population_counts.csv"),
    )


def write_json(obj, path):
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=default)


def validate(version_dir):
    """Re-read a written version and confirm the stored lock still matches the file."""
    d = Path(version_dir)
    with open(d / "manifest.json", encoding="utf-8") as f:
        m = json.load(f)
    inter = pd.read_parquet(d / "interactions.parquet", columns=["row_id", "window"])
    test_ids = inter.loc[inter["window"] == "test", "row_id"]
    ok = hash_ids(test_ids) == m["locks"]["test_row_ids_sha256"]
    return ok, m
