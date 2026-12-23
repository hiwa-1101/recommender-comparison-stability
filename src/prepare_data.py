"""
prepare_data.py
===============
Data preparation for "Anchored Trust Gating with Pseudo-Cold Augmentation
for Hybrid Rating Prediction" (TW-MPH v2).

What it does (for each dataset):
  1. Loads raw ratings (+ timestamps) and item text (title/genres/features...).
  2. Cleans: drops NaNs, removes duplicate (user, item) pairs (keeps the latest).
  3. Optionally keeps only the last N years (large Amazon categories).
  4. Selects GENUINE cold-start users and items BEFORE any core filtering.
       - cold users: 20% of users with >= K_MAX + MIN_TARGETS interactions
       - cold items: 20% of items (among non-cold-user rows) with the same rule
       - for each cold entity, the first K_MAX interactions (chronological) are
         "reveal" rows; the rest are "target" rows. Targets are the SAME for
         k = 1, 3, 5, so results across k are directly comparable.
  5. Applies optional k-core filtering to the WARM pool only.
  6. Builds two splitting protocols on the warm pool:
       Protocol A  - global temporal split, rolling origins 0.40 / 0.55 / 0.70
                     (window 15% val + 15% test). Main split = split_A_o70.
       Protocol B  - per-user chronological 70/15/15
                     (users with < 3 interactions stay in train).
     Ties in timestamps are broken deterministically by (ts, user, item).
  7. Saves everything as Parquet + a statistics table for the paper.

Usage (inside the activated venv):
  python prepare_data.py
  python prepare_data.py --datasets ml-100k ml-1m
  python prepare_data.py --root datasets --out processed --seed 42
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DATASETS = {
    "ml-100k": dict(kind="ml100k", path="movielens/ml-100k", core=0, years_window=None),
    "ml-1m": dict(kind="ml1m", path="movielens/ml-1m", core=0, years_window=None),
    "amazon_all_beauty": dict(
        kind="amazon",
        review="amazon2023/All_Beauty.jsonl.gz",
        meta="amazon2023/meta_All_Beauty.jsonl.gz",
        core=5,
        years_window=None,
    ),
    "amazon_video_games": dict(
        kind="amazon",
        review="amazon2023/Video_Games.jsonl.gz",
        meta="amazon2023/meta_Video_Games.jsonl.gz",
        core=5,
        years_window=None,
    ),
    # second M2 dataset (model-free screen, 2026-12-09) and its negative control (fails s2')
    "amazon_toys_and_games": dict(
        kind="amazon",
        review="amazon2023/Toys_and_Games.jsonl",
        meta="amazon2023/meta_Toys_and_Games.jsonl",
        core=5,
        years_window=None,
    ),
    "amazon_cds_and_vinyl": dict(
        kind="amazon",
        review="amazon2023/CDs_and_Vinyl.jsonl",
        meta="amazon2023/meta_CDs_and_Vinyl.jsonl",
        core=5,
        years_window=None,
    ),
}

COLD_FRAC_USERS = 0.20
COLD_FRAC_ITEMS = 0.20
K_MAX = 5            # max revealed interactions for cold entities (k in {1,3,5})
MIN_TARGETS = 1      # at least one target interaction after the reveal window
ORIGINS = [0.40, 0.55, 0.70]
WINDOW = 0.15
PER_USER_SPLIT = (0.70, 0.15)  # train, val (rest = test)

ML100K_GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Loaders: each returns (ratings_df[user, item, rating, ts], items_df[item, text])
# with ORIGINAL ids (strings or ints); ts in seconds.
# ----------------------------------------------------------------------------
def load_ml100k(root, cfg):
    d = root / cfg["path"]
    r = pd.read_csv(d / "u.data", sep="\t", names=["user", "item", "rating", "ts"])
    it = pd.read_csv(d / "u.item", sep="|", header=None, encoding="latin-1")
    genre_flags = it.iloc[:, 5:5 + len(ML100K_GENRES)].to_numpy()
    genre_text = [
        " ".join(g for g, f in zip(ML100K_GENRES, row) if f == 1) for row in genre_flags
    ]
    items = pd.DataFrame({
        "item": it[0],
        "text": (it[1].fillna("").astype(str) + " " + pd.Series(genre_text)).str.strip(),
    })
    return r, items


def load_ml1m(root, cfg):
    d = root / cfg["path"]
    r = pd.read_csv(d / "ratings.dat", sep="::", engine="python",
                    names=["user", "item", "rating", "ts"], encoding="latin-1")
    m = pd.read_csv(d / "movies.dat", sep="::", engine="python",
                    names=["item", "title", "genres"], encoding="latin-1")
    items = pd.DataFrame({
        "item": m["item"],
        "text": (m["title"].fillna("") + " " + m["genres"].fillna("").str.replace("|", " ")).str.strip(),
    })
    return r, items


def _iter_jsonl_gz(path):
    """.jsonl.gz (UCSD mirror) or plain .jsonl (Hugging Face mirror); the records are identical."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _as_text(x):
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return " ".join(_as_text(v) for v in x)
    if isinstance(x, dict):
        return " ".join(_as_text(v) for v in x.values())
    return str(x)


def load_amazon(root, cfg):
    users, items, ratings, ts = [], [], [], []
    t0 = time.time()
    for n, rec in enumerate(_iter_jsonl_gz(root / cfg["review"]), 1):
        users.append(rec["user_id"])
        items.append(rec.get("parent_asin") or rec.get("asin"))
        ratings.append(float(rec["rating"]))
        ts.append(int(rec["timestamp"]) // 1000)  # ms -> s
        if n % 1_000_000 == 0:
            log(f"   reviews read: {n:,} ({time.time() - t0:.0f}s)")
    r = pd.DataFrame({"user": users, "item": items, "rating": ratings, "ts": ts})
    del users, items, ratings, ts

    if cfg.get("years_window"):
        cutoff = r["ts"].max() - int(cfg["years_window"] * 365.25 * 86400)
        before = len(r)
        r = r[r["ts"] >= cutoff].reset_index(drop=True)
        log(f"   time window: last {cfg['years_window']} years -> {len(r):,} / {before:,} rows")

    keep = set(r["item"].unique())
    ids, texts = [], []
    for rec in _iter_jsonl_gz(root / cfg["meta"]):
        pid = rec.get("parent_asin")
        if pid in keep:
            parts = [rec.get("title"), rec.get("features"), rec.get("description"),
                     rec.get("categories"), rec.get("store")]
            ids.append(pid)
            texts.append(" ".join(_as_text(p) for p in parts).strip())
    items_df = pd.DataFrame({"item": ids, "text": texts}).drop_duplicates("item", keep="first")
    return r, items_df


LOADERS = {"ml100k": load_ml100k, "ml1m": load_ml1m, "amazon": load_amazon}


# ----------------------------------------------------------------------------
# Processing helpers
# ----------------------------------------------------------------------------
def clean(r):
    r = r.dropna(subset=["user", "item", "rating", "ts"]).copy()
    r["ts"] = r["ts"].astype("int64")
    r["rating"] = r["rating"].astype("float32")
    # deterministic chronological order with tie-breaking
    r = r.sort_values(["ts", "user", "item"], kind="mergesort")
    r = r.drop_duplicates(["user", "item"], keep="last")
    return r.reset_index(drop=True)


def remap(r, items):
    r = r.copy()
    r["user"], user_index = pd.factorize(r["user"])
    r["item"], item_index = pd.factorize(r["item"])
    item_pos = pd.Series(np.arange(len(item_index)), index=item_index)
    items = items[items["item"].isin(item_index)].copy()
    items["item"] = items["item"].map(item_pos).astype("int64")
    # make sure every item in ratings has a row in items (empty text if no metadata)
    full = pd.DataFrame({"item": np.arange(len(item_index))})
    items = full.merge(items, on="item", how="left")
    items["text"] = items["text"].fillna("")
    user_map = pd.DataFrame({"user": np.arange(len(user_index)), "orig_user": user_index.astype(str)})
    item_map = pd.DataFrame({"item": np.arange(len(item_index)), "orig_item": item_index.astype(str)})
    return r, items, user_map, item_map


def select_cold(r, key, frac, rng):
    counts = r.groupby(key).size()
    eligible = np.sort(counts.index[counts >= K_MAX + MIN_TARGETS].to_numpy())
    n = int(round(frac * len(eligible)))
    if n == 0:
        return set()
    return set(rng.choice(eligible, size=n, replace=False).tolist())


def annotate_cold(rows, key):
    rows = rows.sort_values(["ts", "user", "item"], kind="mergesort").copy()
    rows["rank"] = rows.groupby(key).cumcount() + 1  # 1-based chronological rank
    rows["role"] = np.where(rows["rank"] <= K_MAX, "reveal", "target")
    return rows.reset_index(drop=True)


def core_filter(r, k):
    if k <= 0:
        return r
    while True:
        uc = r["user"].map(r["user"].value_counts())
        ic = r["item"].map(r["item"].value_counts())
        mask = (uc >= k) & (ic >= k)
        if mask.all():
            return r.reset_index(drop=True)
        r = r[mask]


def protocol_a(warm):
    """Global temporal split with rolling origins (positional => deterministic ties)."""
    warm = warm.sort_values(["ts", "user", "item"], kind="mergesort").reset_index(drop=True)
    pos = np.arange(len(warm)) / len(warm)
    for o in ORIGINS:
        col = f"split_A_o{int(round(o * 100))}"
        s = np.full(len(warm), "unused", dtype=object)
        s[pos < o] = "train"
        s[(pos >= o) & (pos < o + WINDOW)] = "val"
        s[(pos >= o + WINDOW) & (pos < o + 2 * WINDOW + 1e-12)] = "test"
        warm[col] = s
    return warm


def protocol_b(warm):
    """Per-user chronological split; users with < 3 interactions stay in train."""
    g = warm.groupby("user", sort=False)
    rank = g.cumcount().to_numpy()
    n = g["ts"].transform("size").to_numpy()
    tr_end = np.floor(PER_USER_SPLIT[0] * n).astype(int)
    va_end = np.floor((PER_USER_SPLIT[0] + PER_USER_SPLIT[1]) * n).astype(int)
    s = np.where(rank < tr_end, "train", np.where(rank < va_end, "val", "test"))
    s = np.where(n < 3, "train", s)
    warm["split_B"] = s
    return warm


def describe(name, part, r, items):
    nu, ni, n = r["user"].nunique(), r["item"].nunique(), len(r)
    per_user = r.groupby("user").size()
    dist = r["rating"].round().value_counts(normalize=True).sort_index()
    has_text = items.loc[items["item"].isin(r["item"].unique()), "text"].str.len().gt(0).mean()
    return {
        "dataset": name,
        "part": part,
        "users": nu,
        "items": ni,
        "interactions": n,
        "sparsity_%": round(100 * (1 - n / (nu * ni)), 4) if nu and ni else None,
        "mean_rating": round(float(r["rating"].mean()), 4),
        "rating_dist": "; ".join(f"{int(k)}:{v:.3f}" for k, v in dist.items()),
        "median_inter_per_user": float(per_user.median()),
        "users_lt5": int((per_user < 5).sum()),
        "metadata_coverage_%": round(100 * float(has_text), 2),
        "start": pd.to_datetime(r["ts"].min(), unit="s").date().isoformat(),
        "end": pd.to_datetime(r["ts"].max(), unit="s").date().isoformat(),
    }


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def process(name, cfg, root, out, seed):
    log(f"=== {name} ===")
    rng = np.random.default_rng(seed)
    r, items = LOADERS[cfg["kind"]](root, cfg)
    r = clean(r)
    r, items, user_map, item_map = remap(r, items)
    log(f"   after cleaning: {len(r):,} ratings, {r['user'].nunique():,} users, {r['item'].nunique():,} items")
    stats = [describe(name, "raw_clean", r, items)]

    # 1) genuine cold users (before any filtering)
    cold_u = select_cold(r, "user", COLD_FRAC_USERS, rng)
    cu_mask = r["user"].isin(cold_u)
    # 2) genuine cold items, chosen among rows of non-cold users
    cold_i = select_cold(r[~cu_mask], "item", COLD_FRAC_ITEMS, rng)
    ci_mask = r["item"].isin(cold_i)

    cold_users = annotate_cold(r[cu_mask], "user")
    cold_users["item_is_cold"] = cold_users["item"].isin(cold_i)
    cold_items = annotate_cold(r[ci_mask & ~cu_mask], "item")
    warm = r[~cu_mask & ~ci_mask]
    log(f"   cold users: {len(cold_u):,} ({len(cold_users):,} rows) | cold items: {len(cold_i):,} ({len(cold_items):,} rows)")

    # 3) core filtering on WARM pool only
    before = len(warm)
    warm = core_filter(warm, cfg["core"])
    if cfg["core"]:
        log(f"   {cfg['core']}-core on warm pool: {len(warm):,} / {before:,} rows kept")
    if len(warm) < 10_000 or warm["user"].nunique() < 100:
        raise ValueError(
            f"{name}: warm pool too small after filtering "
            f"({len(warm):,} rows, {warm['user'].nunique():,} users). "
            "This dataset is too sparse at the user level for collaborative models; "
            "nothing was saved."
        )

    # flags: does the cold-user row's item exist in the warm pool? (evaluation code
    # must still check against the TRAIN part of the chosen protocol)
    warm_items = set(warm["item"].unique())
    cold_users["item_in_warm_pool"] = cold_users["item"].isin(warm_items)
    warm_users = set(warm["user"].unique())
    cold_items["user_in_warm_pool"] = cold_items["user"].isin(warm_users)

    # 4) splits
    warm = protocol_a(warm)
    warm = protocol_b(warm)

    stats.append(describe(name, "warm_pool", warm, items))
    if len(cold_users):
        stats.append(describe(name, "cold_users", cold_users, items))
    if len(cold_items):
        stats.append(describe(name, "cold_items", cold_items, items))

    # 5) save
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    warm.to_parquet(d / "interactions_warm.parquet", index=False)
    cold_users.to_parquet(d / "cold_users.parquet", index=False)
    cold_items.to_parquet(d / "cold_items.parquet", index=False)
    items.to_parquet(d / "items.parquet", index=False)
    user_map.to_parquet(d / "user_map.parquet", index=False)
    item_map.to_parquet(d / "item_map.parquet", index=False)

    split_counts = {c: warm[c].value_counts().to_dict() for c in warm.columns if c.startswith("split_")}
    meta = dict(dataset=name, seed=seed, config=cfg, cold_frac_users=COLD_FRAC_USERS,
                cold_frac_items=COLD_FRAC_ITEMS, k_max=K_MAX, min_targets=MIN_TARGETS,
                origins=ORIGINS, window=WINDOW, per_user_split=PER_USER_SPLIT,
                split_counts=split_counts)
    with open(d / "info.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    log(f"   saved to {d}")
    for c, v in split_counts.items():
        log(f"   {c}: {v}")
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="datasets")
    p.add_argument("--out", default="processed")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_stats = []
    for name in a.datasets:
        try:
            all_stats += process(name, DATASETS[name], root, out, a.seed)
        except FileNotFoundError as e:
            log(f"   SKIPPED {name}: file not found -> {e.filename}")
        except ValueError as e:
            log(f"   SKIPPED {e}")
    if all_stats:
        df = pd.DataFrame(all_stats)
        # keep stats of datasets processed in earlier runs
        old_path = out / "dataset_statistics.csv"
        if old_path.exists():
            old = pd.read_csv(old_path)
            old = old[~old["dataset"].isin(df["dataset"].unique())]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(out / "dataset_statistics.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 200)
        print("\n" + df[["dataset", "part", "users", "items", "interactions", "sparsity_%",
                         "mean_rating", "users_lt5", "metadata_coverage_%", "start", "end"]].to_string(index=False))
        log(f"statistics table -> {out / 'dataset_statistics.csv'}")


if __name__ == "__main__":
    sys.exit(main())
