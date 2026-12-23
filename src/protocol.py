"""
protocol.py
===========
Three filter/split protocols built from ONE cleaned raw log with ONE set of
absolute time boundaries.  The only differences between them are the order of
core filtering and temporal splitting, and what happens to entities that do not
survive the train-window filter.

    FS1  filter-then-split : k-core on the whole warm log, then split  (current practice, fixed boundaries)
    SFP  split-then-filter : k-core on the train window only; val/test rows of
                             non-surviving entities are DROPPED   (projection, = V2 of Gusak & Frolov 2026)
    SFK  split-then-filter : k-core on the train window only; val/test rows of
                             non-surviving entities are KEPT and flagged as cold (our main protocol)

Definitions (see the research plan, "H1 final spec", section 1)
---------------------------------------------------------------
W   warm pool = cleaned raw log minus every row of the held-out cold entities (C-hold)
T   rows of W with ts <= t_val (train window)
TV  rows of W with ts <= t_test (train + val windows)
Core_k(G) = output of prepare_data.core_filter (iterative removal of users/items with < k events)

Entity stratum:  E0 in Core(T);  E1 in Core(W) but not Core(T);  E2 otherwise.
E1 support channel: "val" if in Core(TV), else "test".
Row stratum (any row) = max(stratum(user), stratum(item)).

Monotonicity: T subset of W  =>  Core(T) subset of Core(W), so
    eval rows of SFP = stratum 0,  of FS1 = strata 0-1,  of SFK = strata 0-2.
These identities are CHECKED on real ids (L11); they are not assumed.

Cold status at prediction time t_k (= t_val for every model built in this study):
    protocol_cold : the entity has no row in the train set of THIS version
    raw_cold      : the entity has no event with ts <= t_k in the cleaned raw log
    C-nat         : raw_cold entity that is not held out.  Evaluation group only, never a feature.

Nothing here reads labels for any decision: boundaries use timestamps only and
the filters use counts only.
"""

import numpy as np
import pandas as pd

from prepare_data import (COLD_FRAC_ITEMS, COLD_FRAC_USERS, DATASETS, K_MAX, LOADERS,
                          MIN_TARGETS, clean, core_filter, remap, select_cold)

VERSIONS = ("FS1", "SFP", "SFK")
VERSION_INFO = {
    "FS1": dict(order="filter-then-split", filter_scope="whole warm log (all windows)",
                retain_nonsurvivors=False),
    "SFP": dict(order="split-then-filter", filter_scope="train window only",
                retain_nonsurvivors=False),
    "SFK": dict(order="split-then-filter", filter_scope="train window only",
                retain_nonsurvivors=True),
}
QUANTILES = {"t_val": 0.70, "t_valB": 0.775, "t_test": 0.85}
WINDOWS = ("train", "valA", "valB", "test")
EVAL_WINDOWS = ("valA", "valB", "test")
TIE_RULE = "an event with ts <= t belongs to the window that ends at t"
CORE_COLS = ["row_id", "user", "item"]


# ----------------------------------------------------------------------------
# raw stage
# ----------------------------------------------------------------------------
def build_raw(name, root, seed):
    """Load, clean, remap and select held-out cold entities exactly as prepare_data.process does."""
    cfg = DATASETS[name]
    r, items = LOADERS[cfg["kind"]](root, cfg)
    r = clean(r)
    r, items, user_map, item_map = remap(r, items)
    r = r.reset_index(drop=True)

    # identical calls, identical order, identical rng => identical held-out sets as legacy
    rng = np.random.default_rng(seed)
    cold_u = select_cold(r, "user", COLD_FRAC_USERS, rng)
    cu_mask = r["user"].isin(cold_u).to_numpy()
    cold_i = select_cold(r[~cu_mask], "item", COLD_FRAC_ITEMS, rng)
    ci_mask = r["item"].isin(cold_i).to_numpy()

    r.insert(0, "row_id", np.arange(len(r), dtype=np.int64))
    hold_role = np.where(cu_mask, "cold_user", np.where(ci_mask, "cold_item", ""))
    r["heldout"] = hold_role
    return dict(
        cfg=cfg, raw=r, items=items, user_map=user_map, item_map=item_map,
        heldout_users=np.sort(np.fromiter(cold_u, dtype=np.int64, count=len(cold_u))),
        heldout_items=np.sort(np.fromiter(cold_i, dtype=np.int64, count=len(cold_i))),
        heldout_rule=dict(
            frac_users=COLD_FRAC_USERS, frac_items=COLD_FRAC_ITEMS,
            min_events=K_MAX + MIN_TARGETS, seed=seed,
            selection_uses_full_history=True, online_valid=False,
            note=("Held-out cold entities are chosen with a minimum event count over the WHOLE log. "
                  "This benchmark is not an online scenario. Equal hashes with legacy only show "
                  "that the sets are identical, not that the selection is free of look-ahead."),
        ),
    )


def time_boundaries(raw):
    """Absolute boundaries from the cleaned raw log (all rows, held-out included)."""
    ts = np.sort(raw["ts"].to_numpy(dtype=np.int64))
    n = len(ts)
    out = {}
    for key, q in QUANTILES.items():
        pos = max(int(np.ceil(q * n)) - 1, 0)        # inverted-CDF quantile
        out[key] = int(ts[pos])
    out["t_start"], out["t_end"] = int(ts[0]), int(ts[-1])
    if not (out["t_val"] < out["t_valB"] < out["t_test"] < out["t_end"]):
        raise ValueError(f"degenerate boundaries {out}: too many timestamp ties")
    return out


def assign_window(ts, b):
    ts = np.asarray(ts, dtype=np.int64)
    return np.select(
        [ts <= b["t_val"], ts <= b["t_valB"], ts <= b["t_test"]],
        ["train", "valA", "valB"], default="test",
    ).astype(object)


# ----------------------------------------------------------------------------
# cores and strata
# ----------------------------------------------------------------------------
def k_core(rows, k):
    """Row ids, users and items of Core_k(rows) using the legacy core_filter."""
    c = core_filter(rows[CORE_COLS].reset_index(drop=True), k)
    return dict(rows=np.sort(c["row_id"].to_numpy(dtype=np.int64)),
                users=np.unique(c["user"].to_numpy()), items=np.unique(c["item"].to_numpy()),
                frame=c)


def compute_cores(W, k):
    win = W["window"].to_numpy()
    cores = {
        "T": k_core(W[win == "train"], k),
        "TV": k_core(W[win != "test"], k),
        "W": k_core(W, k),
    }
    strata = {}
    for key, kind in (("user", "users"), ("item", "items")):
        ids = np.unique(W[key].to_numpy())
        in_t = np.isin(ids, cores["T"][kind])
        in_w = np.isin(ids, cores["W"][kind])
        in_tv = np.isin(ids, cores["TV"][kind])
        s = np.where(in_t, 0, np.where(in_w, 1, 2)).astype(np.int8)
        ch = np.where(s == 1, np.where(in_tv, "val", "test"), "").astype(object)
        strata[key] = pd.DataFrame({"id": ids, "stratum": s, "e1_channel": ch})
    return cores, strata


def raw_history(raw, b):
    """Per-entity raw statistics at t_k = t_val (the knowledge cutoff of every model here)."""
    out = {}
    pre = raw["ts"].to_numpy() <= b["t_val"]
    for key in ("user", "item"):
        g = raw.groupby(key)["ts"]
        first = g.min()
        n_pre = raw.loc[pre].groupby(key).size().reindex(first.index).fillna(0).astype(np.int64)
        out[key] = pd.DataFrame({"id": first.index.to_numpy(), "first_raw_ts": first.to_numpy(),
                                 "n_raw_pre": n_pre.to_numpy()})
    return out


def _lookup(ids, table, col, default):
    pos = pd.Index(table["id"].to_numpy()).get_indexer(ids)
    vals = table[col].to_numpy()
    res = np.full(len(ids), default, dtype=vals.dtype if default is not None else object)
    ok = pos >= 0
    res[ok] = vals[pos[ok]]
    return res


# ----------------------------------------------------------------------------
# one version
# ----------------------------------------------------------------------------
def build_version(version, W, cores, strata, rawhist, k):
    win = W["window"].to_numpy()
    rid = W["row_id"].to_numpy()
    is_eval = win != "train"
    u_str = _lookup(W["user"].to_numpy(), strata["user"], "stratum", np.int8(2)).astype(np.int8)
    i_str = _lookup(W["item"].to_numpy(), strata["item"], "stratum", np.int8(2)).astype(np.int8)
    row_str = np.maximum(u_str, i_str)

    in_core_w = np.isin(rid, cores["W"]["rows"])
    in_core_t = np.isin(rid, cores["T"]["rows"])
    if version == "FS1":
        keep_train = (~is_eval) & in_core_w
        keep_eval = is_eval & in_core_w
        why_train, why_eval = "core_whole_log", "core_whole_log"
    elif version == "SFP":
        keep_train = (~is_eval) & in_core_t
        keep_eval = is_eval & (u_str == 0) & (i_str == 0)
        why_train, why_eval = "core_train_window", "projection_to_train_survivors"
    elif version == "SFK":
        keep_train = (~is_eval) & in_core_t
        keep_eval = is_eval.copy()
        why_train, why_eval = "core_train_window", ""
    else:
        raise ValueError(version)
    keep = keep_train | keep_eval

    df = W.loc[keep, ["row_id", "user", "item", "rating", "ts", "window"]].reset_index(drop=True)
    df["u_stratum"], df["i_stratum"], df["stratum"] = u_str[keep], i_str[keep], row_str[keep]

    train = df[df["window"] == "train"]
    train_users = np.unique(train["user"].to_numpy())
    train_items = np.unique(train["item"].to_numpy())
    u = df["user"].to_numpy()
    it = df["item"].to_numpy()
    df["protocol_cold_u"] = ~np.isin(u, train_users)
    df["protocol_cold_i"] = ~np.isin(it, train_items)
    df["raw_cold_u"] = _lookup(u, rawhist["user"], "n_raw_pre", np.int64(0)) == 0
    df["raw_cold_i"] = _lookup(it, rawhist["item"], "n_raw_pre", np.int64(0)) == 0
    # C-nat is an EVALUATION group (held-out entities are not in W, so raw_cold == C-nat here)
    df["cnat_u"], df["cnat_i"] = df["raw_cold_u"], df["raw_cold_i"]

    removed = W.loc[~keep, ["row_id", "window"]].reset_index(drop=True)
    removed["reason"] = np.where(removed["window"].to_numpy() == "train", why_train, why_eval)

    # per-entity population table for this version
    n_train_u = train.groupby("user").size()
    n_train_i = train.groupby("item").size()
    pops = []
    for key, n_tr in (("user", n_train_u), ("item", n_train_i)):
        s = strata[key].copy()
        s.insert(0, "type", key)
        s["first_raw_ts"] = _lookup(s["id"].to_numpy(), rawhist[key], "first_raw_ts", np.int64(-1))
        s["n_raw_pre"] = _lookup(s["id"].to_numpy(), rawhist[key], "n_raw_pre", np.int64(0))
        s["raw_cold"] = s["n_raw_pre"] == 0
        s["n_train"] = n_tr.reindex(s["id"].to_numpy()).fillna(0).astype(np.int64).to_numpy()
        s["in_train"] = s["n_train"] > 0
        present = np.unique(df[key].to_numpy())
        s["in_version"] = np.isin(s["id"].to_numpy(), present)
        pops.append(s)
    populations = pd.concat(pops, ignore_index=True)

    # fitted-train core violation (Gusak & Frolov 2026, eq. 2); zero by construction for SF*
    viol = {}
    for key, n_tr in (("users", n_train_u), ("items", n_train_i)):
        viol[key] = float((n_tr < k).mean()) if (k > 0 and len(n_tr)) else 0.0

    return dict(interactions=df, removed=removed, populations=populations,
                train_users=train_users, train_items=train_items, violation=viol)


# ----------------------------------------------------------------------------
# convenience loader for later stages
# ----------------------------------------------------------------------------
def load_version(processed, dataset, version):
    from pathlib import Path
    d = Path(processed) / dataset / "protocols" / version
    return dict(
        dir=d,
        interactions=pd.read_parquet(d / "interactions.parquet"),
        populations=pd.read_parquet(d / "populations.parquet"),
    )
