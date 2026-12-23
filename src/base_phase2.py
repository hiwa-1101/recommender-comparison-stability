"""
base_phase2.py
==============
Phase 2 of the H1 diagnostic: base models for two model sets, inner tuning,
predictions with fallback-mode columns, provenance, and checks L2-L5, L12,
L13 (model part) and L15.

    M_FS  fitted on the train set of FS1 (filter-then-split)
    M_SF  fitted on the train set shared by SFP and SFK (split-then-filter)

Rules (research plan, H1 final spec)
------------------------------------
* Base hyperparameters come ONLY from an inner window: the last 10 % of the
  train window in time.  Models are fitted on the earlier 90 %, scored on the
  inner window, and the chosen configuration is refitted on the full train set.
  The inner fit set is NOT re-filtered.  No validation label is used for tuning.
* P3 is dropped.  Models: P1 BiasedMF (ALS), P2 ContentModel (TF-IDF), P4 StatBias.
* Predictions (dev phase only):
    - every val-A / val-B row of SFK (the superset of all versions), for BOTH
      model sets.  Rows outside a model set's own protocol are flagged
      in_protocol = False (e.g. stratum-2 rows for M_FS);
    - C-hold cold users / cold items, DEV entities only, k in {1, 3, 5}.
  Test rows and C-hold test entities are never predicted here (L8).
* History used at prediction time
    val rows ......... the model set's train set (t_k = t_val)
    cold-user rows ... the first k reveal rows of that cold user (no train history)
    cold-item rows ... user history = train set; item history = first k reveal rows
* Every row carries *_mode columns describing how each base model produced it.

Usage (from the repository root, after build_protocols.py):
  python base_phase2.py --datasets ml-100k
  python base_phase2.py --datasets ml-1m amazon_video_games

Output: processed/<ds>/phase2/<MFS|MSF>/
          preds_val.parquet, preds_cold_user_dev_k{1,3,5}.parquet,
          preds_cold_item_dev_k{1,3,5}.parquet, hyperparams.json, inner_tuning.json,
          inner_grid.csv, base_metrics_dev.csv, provenance.json, models.joblib
        processed/<ds>/phase2/checks_phase2.json
Exit code 1 if any check fails.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

import leakage_checks as LC
from base_models import BiasedMF, ContentModel, StatBias, context_features, rmse
from gating import entity_split
from manifest import code_hashes, hash_ids, write_json
from prepare_data import annotate_cold

HERE = Path(__file__).resolve().parent
CODE_FILES = [HERE / f for f in ("base_phase2.py", "base_models.py", "leakage_checks.py",
                                 "manifest.py", "protocol.py", "gating.py", "prepare_data.py")]
SEED = 42
INNER_FRAC = 0.10
KS = (1, 3, 5)
N_FEATURES = 800
CHUNK_USERS = 50_000
COLS = ["row_id", "user", "item", "rating", "ts"]

# ordered from least to most shrinkage, so "on grid edge" means the first or last entry
GRID_P4 = [(0.5, 0.5), (1, 1), (2, 2), (5, 5), (10, 10), (25, 10), (50, 25)]
GRID_P1 = [(d, lam) for d in (16, 32, 64) for lam in (2.0, 5.0, 10.0, 20.0)]
GRID_P2 = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
MODEL_SETS = {"MFS": "FS1", "MSF": "SFK"}   # which protocol's train set each model set uses


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# inner tuning
# ----------------------------------------------------------------------------
def inner_split(train):
    ts = np.sort(train["ts"].to_numpy(dtype=np.int64))
    pos = max(int(np.ceil((1 - INNER_FRAC) * len(ts))) - 1, 0)
    t_inner = int(ts[pos])
    fit = train[train["ts"] <= t_inner]
    tune = train[train["ts"] > t_inner]
    return fit, tune, t_inner


def tune_report(fit, tune):
    fu, fi = set(fit["user"].unique()), set(fit["item"].unique())
    ku = tune["user"].isin(fu).to_numpy()
    ki = tune["item"].isin(fi).to_numpy()
    return dict(
        fit_rows=int(len(fit)), fit_users=int(fit["user"].nunique()), fit_items=int(fit["item"].nunique()),
        tune_rows=int(len(tune)), tune_users=int(tune["user"].nunique()), tune_items=int(tune["item"].nunique()),
        tune_users_known=int(tune.loc[ku, "user"].nunique()), tune_users_unknown=int(tune.loc[~ku, "user"].nunique()),
        tune_items_known=int(tune.loc[ki, "item"].nunique()), tune_items_unknown=int(tune.loc[~ki, "item"].nunique()),
        tune_rows_by_mode={"user_known&item_known": int((ku & ki).sum()), "user_known&item_unknown": int((ku & ~ki).sum()),
                           "user_unknown&item_known": int((~ku & ki).sum()), "joint_unknown": int((~ku & ~ki).sum())},
        fit_set_refiltered=False,
    )


def tune_inner(fit, tune, items):
    y = tune["rating"].to_numpy()
    rows = []
    for li, lu in GRID_P4:
        p = StatBias(li, lu).fit(fit).predict(tune, fit)
        rows.append(dict(model="p4", config=json.dumps(dict(lam_i=li, lam_u=lu)), rmse=rmse(y, p)))
    for d, lam in GRID_P1:
        m = BiasedMF(d=d, lam=lam, lam_b=lam, n_iter=10, seed=SEED).fit(fit)
        rows.append(dict(model="p1", config=json.dumps(dict(d=d, lam=lam, lam_b=lam)), rmse=rmse(y, m.predict(tune, fit))))
        log(f"      P1 d={d} lam={lam}: inner RMSE {rows[-1]['rmse']:.4f}")
    base = ContentModel(n_features=N_FEATURES).fit(fit, items)
    for beta in GRID_P2:
        m = ContentModel(n_features=N_FEATURES, beta=beta).fit(fit, items, shared=base)
        rows.append(dict(model="p2", config=json.dumps(dict(beta=beta)), rmse=rmse(y, m.predict(tune, fit))))
    grid = pd.DataFrame(rows)
    best = {m: json.loads(g.loc[g["rmse"].idxmin(), "config"]) for m, g in grid.groupby("model")}
    edge = {}
    for m, g in grid.groupby("model"):
        idx = int(np.argmin(g["rmse"].to_numpy()))
        edge[m] = idx in (0, len(g) - 1)
    return best, grid, edge


# ----------------------------------------------------------------------------
# prediction with mode columns
# ----------------------------------------------------------------------------
class BaseSet:
    def __init__(self, train, items, hp):
        self.train = train
        self.p1 = BiasedMF(**hp["p1"], n_iter=15, seed=SEED).fit(train)
        self.p2 = ContentModel(n_features=N_FEATURES, **hp["p2"]).fit(train, items)
        self.p4 = StatBias(**hp["p4"]).fit(train)
        self.train_items = np.unique(train["item"].to_numpy())
        self.train_item_counts = train.groupby("item").size()
        self.vocab_items = self.train_items          # TF-IDF vocabulary is fitted on these items' text

    def _run(self, pairs, user_hist, item_hist):
        out = pd.DataFrame(index=pairs.index)
        out["p1"] = self.p1.predict(pairs, user_hist, item_hist)
        out["p2"], out["cos_ui"] = self.p2.predict(pairs, user_hist, return_cos=True)
        out["p4"] = self.p4.predict(pairs, user_hist, item_hist)
        for k, v in context_features(pairs, user_hist, self.train_item_counts, item_hist, self.p2.coverage).items():
            out[k] = v
        return out

    def predict(self, pairs, user_hist, item_hist=None):
        """Batched by user; a row's prediction depends only on its own user's and item's history."""
        pairs = pairs.reset_index(drop=True)
        users = pairs["user"].to_numpy()
        uniq = np.unique(users)
        parts = []
        for s in range(0, len(uniq), CHUNK_USERS):
            m = np.isin(users, uniq[s:s + CHUNK_USERS])
            sub = pairs[m]
            uh = user_hist[user_hist["user"].isin(uniq[s:s + CHUNK_USERS])]
            parts.append(self._run(sub, uh, item_hist))
        res = pd.concat(parts).sort_index()
        out = pd.concat([pairs, res], axis=1)
        return self.add_modes(out, user_hist, item_hist)

    def add_modes(self, df, user_hist, item_hist):
        has_u = df["n_u"].to_numpy() > 0
        in_train_i = np.isin(df["item"].to_numpy(), self.train_items)
        in_hist_i = np.zeros(len(df), dtype=bool)
        if item_hist is not None and len(item_hist):
            in_hist_i = np.isin(df["item"].to_numpy(), item_hist["item"].unique())
        u_mode = np.where(has_u, "hist", "none")
        i_mode = np.where(in_hist_i, "foldin", np.where(in_train_i, "train", "none"))
        bias_mode = np.char.add(np.char.add("u:", u_mode.astype(str)), np.char.add("|i:", i_mode.astype(str)))
        df["p1_mode"] = bias_mode
        df["p4_mode"] = bias_mode
        c = df["c_i"].to_numpy()
        df["p2_mode"] = np.where(~has_u, "global_mean", np.where(c <= 0, "user_mean", "content"))
        df["degenerate"] = (~has_u) & (i_mode == "none")
        P = df[["p1", "p2", "p4"]].to_numpy()
        df["base_spread"] = P.max(axis=1) - P.min(axis=1)
        return df


# ----------------------------------------------------------------------------
# data assembly
# ----------------------------------------------------------------------------
def load_inputs(pdir):
    prot = pdir / "protocols"
    inter = {v: pd.read_parquet(prot / v / "interactions.parquet") for v in ("FS1", "SFP", "SFK")}
    raw = pd.read_parquet(pdir / "raw" / "raw_clean.parquet")
    items = pd.read_parquet(pdir / "raw" / "items.parquet")
    with open(pdir / "raw" / "boundaries.json", encoding="utf-8") as f:
        b = json.load(f)["boundaries"]
    return inter, raw, items, b


def cold_sets(raw):
    cu = annotate_cold(raw.loc[raw["heldout"] == "cold_user", COLS], "user")
    ci = annotate_cold(raw.loc[raw["heldout"] == "cold_item", COLS], "item")
    dev_users = np.array(sorted(entity_split(cu.loc[cu["role"] == "target", "user"].to_numpy())), dtype=np.int64)
    dev_items = np.array(sorted(entity_split(ci.loc[ci["role"] == "target", "item"].to_numpy())), dtype=np.int64)
    return cu, ci, dev_users, dev_items


def metrics_table(name, df, groups):
    rows = []
    y = df["rating"].to_numpy()
    for gname, mask in groups:
        if mask.sum() == 0:
            continue
        r = dict(file=name, group=gname, n=int(mask.sum()), users=int(df.loc[mask, "user"].nunique()))
        for m in ("p1", "p2", "p4"):
            r[f"RMSE_{m}"] = round(rmse(y[mask], df.loc[mask, m].to_numpy()), 4)
        r["mean_rating"] = round(float(y[mask].mean()), 4)
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------
# per dataset
# ----------------------------------------------------------------------------
def process(name, processed):
    t0 = time.time()
    pdir = processed / name
    log(f"=== {name} ===")
    inter, raw, items, b = load_inputs(pdir)
    t_k = b["t_val"]

    sfk = inter["SFK"]
    val = sfk[sfk["window"].isin(["valA", "valB"])].reset_index(drop=True)
    fs1_eval = set(inter["FS1"].loc[inter["FS1"]["window"] != "train", "row_id"].tolist())
    sfp_val_ids = inter["SFP"].loc[inter["SFP"]["window"].isin(["valA", "valB"]), "row_id"].to_numpy()
    cu, ci, dev_users, dev_items = cold_sets(raw)
    cu_dev_t = cu[(cu["role"] == "target") & cu["user"].isin(dev_users)]
    ci_dev_t = ci[(ci["role"] == "target") & ci["item"].isin(dev_items)]
    log(f"   val rows (SFK superset) {len(val):,} | cold-user dev targets {len(cu_dev_t):,} | cold-item dev targets {len(ci_dev_t):,}")

    out_root = pdir / "phase2"
    code = code_hashes(CODE_FILES)
    results, checks, metric_rows = {}, [], []
    for mset, version in MODEL_SETS.items():
        log(f"--- {mset} (train of {version}) ---")
        train = inter[version].loc[inter[version]["window"] == "train", COLS].reset_index(drop=True)
        fit, tune, t_inner = inner_split(train)
        rep = tune_report(fit, tune)
        log(f"   inner tuning: fit {rep['fit_rows']:,} | tune {rep['tune_rows']:,} (t_inner {t_inner})")
        hp, grid, edge = tune_inner(fit, tune, items)
        log(f"   chosen {hp} | on grid edge: {edge}")
        bs = BaseSet(train, items, hp)

        preds, prov_pred = {}, {}
        # val rows (history = train)
        pv = bs.predict(val[COLS + ["window", "stratum", "protocol_cold_u", "protocol_cold_i",
                                    "raw_cold_u", "raw_cold_i", "cnat_u", "cnat_i"]], train)
        pv["in_protocol"] = pv["row_id"].isin(fs1_eval).to_numpy() if mset == "MFS" else True
        pv["user_in_train"] = pv["user"].isin(train["user"].unique())
        pv["item_in_train"] = pv["item"].isin(bs.train_items)
        preds["preds_val"] = pv
        prov_pred["preds_val"] = dict(rows=int(len(pv)), row_ids_sha256=hash_ids(pv["row_id"]),
                                      history="train", history_rows_sha256=hash_ids(train["row_id"]),
                                      history_max_ts=int(train["ts"].max()))
        # C-hold dev
        for k in KS:
            rev = cu[(cu["role"] == "reveal") & (cu["rank"] <= k)]
            d = bs.predict(cu_dev_t[COLS], rev[COLS])
            d["aligned"] = d["ts"].to_numpy() > t_k
            preds[f"preds_cold_user_dev_k{k}"] = d
            prov_pred[f"preds_cold_user_dev_k{k}"] = dict(
                rows=int(len(d)), row_ids_sha256=hash_ids(d["row_id"]), history=f"reveal rank<={k} of cold users",
                history_rows_sha256=hash_ids(rev["row_id"]), history_max_ts=int(rev["ts"].max()))
            rev_i = ci[(ci["role"] == "reveal") & (ci["rank"] <= k)]
            d = bs.predict(ci_dev_t[COLS], train, item_hist=rev_i[COLS])
            d["aligned"] = d["ts"].to_numpy() > t_k
            d["user_in_train"] = d["user"].isin(train["user"].unique())
            preds[f"preds_cold_item_dev_k{k}"] = d
            prov_pred[f"preds_cold_item_dev_k{k}"] = dict(
                rows=int(len(d)), row_ids_sha256=hash_ids(d["row_id"]),
                history=f"user: train; item: reveal rank<={k} of cold items",
                history_rows_sha256=hash_ids(np.r_[train["row_id"].to_numpy(), rev_i["row_id"].to_numpy()]),
                history_max_ts=int(max(train["ts"].max(), rev_i["ts"].max())))
        log(f"   predictions done ({time.time() - t0:.0f}s)")

        # ---------------- write ----------------
        odir = out_root / mset
        odir.mkdir(parents=True, exist_ok=True)
        for fname, df in preds.items():
            df.to_parquet(odir / f"{fname}.parquet", index=False)
        grid.to_csv(odir / "inner_grid.csv", index=False)
        write_json(dict(dataset=name, model_set=mset, train_of=version, hp=hp, grid_edge=edge,
                        p1_final_iter=15, n_features=N_FEATURES, seed=SEED), odir / "hyperparams.json")
        write_json(dict(t_inner=t_inner, inner_frac=INNER_FRAC, **rep), odir / "inner_tuning.json")
        joblib.dump(dict(p1=bs.p1, p2=bs.p2, p4=bs.p4, hp=hp), odir / "models.joblib", compress=3)

        # metrics (dev only, descriptive)
        v = pv
        groups = [(f"{w}|stratum{s}", ((v["window"] == w) & (v["stratum"] == s)).to_numpy())
                  for w in ("valA", "valB") for s in (0, 1, 2)]
        groups += [(f"{w}|degenerate", ((v["window"] == w) & v["degenerate"]).to_numpy()) for w in ("valA", "valB")]
        for r in metric_rows_for(mset, "preds_val", v, groups):
            metric_rows.append(r)
        for k in KS:
            for kind in ("user", "item"):
                f = f"preds_cold_{kind}_dev_k{k}"
                d = preds[f]
                g = [("aligned", d["aligned"].to_numpy()), ("earlier", ~d["aligned"].to_numpy())]
                if kind == "item":
                    g += [("aligned|joint", (d["aligned"] & ~d["user_in_train"]).to_numpy()),
                          ("aligned|warmuser", (d["aligned"] & d["user_in_train"]).to_numpy())]
                metric_rows.extend(metric_rows_for(mset, f, d, g))

        prov = dict(
            dataset=name, model_set=mset, train_of=version, phase="dev", seed=SEED, code_sha256=code,
            library_versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                                  sklearn=sklearn.__version__),
            t_k=t_k,
            train=dict(rows=int(len(train)), row_ids_sha256=hash_ids(train["row_id"]),
                       ts_max=int(train["ts"].max())),
            inner_fit=dict(rows=int(len(fit)), row_ids_sha256=hash_ids(fit["row_id"]), ts_max=int(fit["ts"].max())),
            tune_window=dict(rows=int(len(tune)), row_ids_sha256=hash_ids(tune["row_id"]),
                             ts_min=int(tune["ts"].min()) if len(tune) else None, t_inner=t_inner),
            hyperparameters=hp,
            fitted_objects=dict(
                p1=dict(fit_rows_sha256=hash_ids(train["row_id"]), type="BiasedMF ALS"),
                p2=dict(fit_rows_sha256=hash_ids(train["row_id"]), type="ContentModel TF-IDF",
                        vocabulary_items=int(len(bs.vocab_items)), vocabulary_items_sha256=hash_ids(bs.vocab_items)),
                p4=dict(fit_rows_sha256=hash_ids(train["row_id"]), type="StatBias"),
            ),
            predictions=prov_pred,
            not_produced=["test rows", "C-hold test entities"],
        )
        write_json(prov, odir / "provenance.json")
        results[mset] = dict(train=train, fit=fit, tune=tune, bs=bs, preds=preds, prov=prov,
                             cu=cu, ci=ci, raw=raw, t_k=t_k)

    pd.DataFrame(metric_rows).to_csv(out_root / "base_metrics_dev.csv", index=False)

    # ---------------- checks ----------------
    sfp_train_ids = inter["SFP"].loc[inter["SFP"]["window"] == "train", "row_id"].to_numpy()
    for mset in MODEL_SETS:
        R = results[mset]
        checks += [
            LC.check_L2(mset, R["train"], R["fit"], R["tune"], val),
            LC.check_L3(mset, R["train"], R["preds"]),
            LC.check_L4(mset, R["preds"], R["prov"], R["t_k"], R["raw"]),
            LC.check_L5(mset, R["bs"], R["train"]),
            LC.check_L15(mset, out_root / mset),
        ]
    checks.append(LC.check_L12(results["MSF"], sfp_train_ids, sfp_val_ids, val))
    checks.append(LC.check_L13_models(results, k_zero=bool(
        set(inter["FS1"].loc[inter["FS1"]["window"] == "train", "row_id"]) ==
        set(inter["SFK"].loc[inter["SFK"]["window"] == "train", "row_id"]))))
    write_json(dict(dataset=name, checks=checks), out_root / "checks_phase2.json")
    failed = [c["check"] for c in checks if c["status"] == "fail"]
    for c in checks:
        log(f"   [{c['status'].upper():>14}] {c['check']}")
    log(f"   saved to {out_root}  ({time.time() - t0:.0f}s)")
    return failed


def metric_rows_for(mset, fname, df, groups):
    rows = metrics_table(fname, df, groups)
    for r in rows:
        r["model_set"] = mset
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--datasets", nargs="+", default=["ml-100k", "ml-1m", "amazon_video_games"])
    a = ap.parse_args()
    processed = Path(a.processed)
    any_fail = False
    for name in a.datasets:
        failed = process(name, processed)
        if failed:
            any_fail = True
            log(f"   STOP: failed checks for {name}: {failed}")
    if any_fail:
        sys.exit(1)
    log("all checks passed")


if __name__ == "__main__":
    main()
