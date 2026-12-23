"""
leakage_checks.py
=================
Checks from the H1 leakage checklist.  Phase 1 (protocol construction) runs
L1, L9, L10, L11 and L13.  Every check returns
    dict(check=..., status="pass" | "fail" | "not_available" | "not_applicable", detail=...)
A "fail" stops the pipeline (build_protocols.py exits with code 1).
Later phases add L2-L8, L12, L14 and L15 here.
"""

import numpy as np
import pandas as pd

from manifest import hash_rows
from prepare_data import core_filter


def _res(check, ok, detail, status=None):
    return dict(check=check, status=status or ("pass" if ok else "fail"), detail=detail)


# ----------------------------------------------------------------------------
# L1  temporal order of windows, identical boundaries in every version
# ----------------------------------------------------------------------------
def check_L1(versions, boundaries):
    b = boundaries
    detail, ok = {}, True
    for name, ver in versions.items():
        x = ver["interactions"]
        ts = {w: x.loc[x["window"] == w, "ts"].to_numpy(dtype=np.int64) for w in ("train", "valA", "valB", "test")}
        conds = {
            "max(train) <= t_val": ts["train"].size == 0 or ts["train"].max() <= b["t_val"],
            "t_val < min(valA)": ts["valA"].size == 0 or ts["valA"].min() > b["t_val"],
            "max(valA) <= t_valB": ts["valA"].size == 0 or ts["valA"].max() <= b["t_valB"],
            "t_valB < min(valB)": ts["valB"].size == 0 or ts["valB"].min() > b["t_valB"],
            "max(valB) <= t_test": ts["valB"].size == 0 or ts["valB"].max() <= b["t_test"],
            "t_test < min(test)": ts["test"].size == 0 or ts["test"].min() > b["t_test"],
        }
        detail[name] = {k: bool(v) for k, v in conds.items()}
        ok &= all(conds.values())
    detail["same_boundaries_all_versions"] = True  # one boundaries object is passed to every version
    return _res("L1 temporal order and shared boundaries", ok, detail)


# ----------------------------------------------------------------------------
# L9  held-out cold sets equal to legacy
# ----------------------------------------------------------------------------
def check_L9(raw, legacy_dir):
    cu_path, ci_path = legacy_dir / "cold_users.parquet", legacy_dir / "cold_items.parquet"
    if not (cu_path.exists() and ci_path.exists()):
        return _res("L9 held-out sets equal legacy", False,
                    f"legacy files not found in {legacy_dir}; equality could not be checked",
                    status="not_available")
    new_cu = raw[raw["heldout"] == "cold_user"]
    new_ci = raw[raw["heldout"] == "cold_item"]
    old_cu = pd.read_parquet(cu_path, columns=["user", "item", "ts"])
    old_ci = pd.read_parquet(ci_path, columns=["user", "item", "ts"])
    d = dict(
        cold_user_rows_equal=hash_rows(new_cu) == hash_rows(old_cu),
        cold_item_rows_equal=hash_rows(new_ci) == hash_rows(old_ci),
        n_cold_users=[int(new_cu["user"].nunique()), int(old_cu["user"].nunique())],
        n_cold_items=[int(new_ci["item"].nunique()), int(old_ci["item"].nunique())],
        note="equal sets only; the selection itself uses the whole history (see manifest.heldout)",
    )
    return _res("L9 held-out sets equal legacy", d["cold_user_rows_equal"] and d["cold_item_rows_equal"], d)


# ----------------------------------------------------------------------------
# L10  no entity can be protocol-warm and raw-cold
# ----------------------------------------------------------------------------
def check_L10(versions):
    detail, ok = {}, True
    for name, ver in versions.items():
        x = ver["interactions"]
        bad_u = int((~x["protocol_cold_u"] & x["raw_cold_u"]).sum())
        bad_i = int((~x["protocol_cold_i"] & x["raw_cold_i"]).sum())
        detail[name] = dict(protocol_warm_raw_cold_user_rows=bad_u, protocol_warm_raw_cold_item_rows=bad_i)
        ok &= (bad_u == 0 and bad_i == 0)
    return _res("L10 protocol-warm & raw-cold cell is empty", ok, detail)


# ----------------------------------------------------------------------------
# L11  core property, fixed point, monotonicity and nesting on real ids
# ----------------------------------------------------------------------------
def _core_ok(frame, k):
    if k <= 0 or len(frame) == 0:
        return True, True
    uc = frame["user"].value_counts()
    ic = frame["item"].value_counts()
    prop = bool(uc.min() >= k and ic.min() >= k)
    again = core_filter(frame[["row_id", "user", "item"]].reset_index(drop=True), k)
    fixed = len(again) == len(frame)
    return prop, fixed


def check_L11(W, cores, versions, k):
    d = {}
    for name in ("T", "TV", "W"):
        prop, fixed = _core_ok(cores[name]["frame"], k)
        d[f"core_{name}_all_degrees_ge_k"] = prop
        d[f"core_{name}_fixed_point"] = fixed
    d["users_T_subset_W"] = bool(np.isin(cores["T"]["users"], cores["W"]["users"]).all())
    d["items_T_subset_W"] = bool(np.isin(cores["T"]["items"], cores["W"]["items"]).all())
    d["rows_T_subset_W"] = bool(np.isin(cores["T"]["rows"], cores["W"]["rows"]).all())

    ev = {n: set(v["interactions"].loc[v["interactions"]["window"] != "train", "row_id"].tolist())
          for n, v in versions.items()}
    # independent computation of the expected eval sets from W and the core entity sets
    Wev = W[W["window"] != "train"]
    u, i = Wev["user"].to_numpy(), Wev["item"].to_numpy()
    exp_sfp = set(Wev.loc[np.isin(u, cores["T"]["users"]) & np.isin(i, cores["T"]["items"]), "row_id"])
    exp_fs1 = set(Wev.loc[np.isin(u, cores["W"]["users"]) & np.isin(i, cores["W"]["items"]), "row_id"])
    exp_sfk = set(Wev["row_id"])
    d["SFP_eval_equals_stratum0"] = ev["SFP"] == exp_sfp
    d["FS1_eval_equals_strata01"] = ev["FS1"] == exp_fs1
    d["SFK_eval_equals_all_W_eval"] = ev["SFK"] == exp_sfk
    d["nesting_SFP_FS1_SFK"] = ev["SFP"] <= ev["FS1"] <= ev["SFK"]
    x = versions["SFK"]["interactions"]
    xe = x[x["window"] != "train"]
    d["FS1_eval_equals_SFK_rows_with_stratum_le_1"] = ev["FS1"] == set(xe.loc[xe["stratum"] <= 1, "row_id"])
    d["SFP_eval_equals_SFK_rows_with_stratum_0"] = ev["SFP"] == set(xe.loc[xe["stratum"] == 0, "row_id"])
    tr = {n: set(v["interactions"].loc[v["interactions"]["window"] == "train", "row_id"].tolist())
          for n, v in versions.items()}
    d["SFP_train_equals_SFK_train"] = tr["SFP"] == tr["SFK"]
    d["SF_train_subset_FS1_train"] = tr["SFK"] <= tr["FS1"]
    d["n_eval_rows"] = {n: len(s) for n, s in ev.items()}
    ok = all(v for key, v in d.items() if isinstance(v, bool))
    return _res("L11 core property, monotonicity and nesting", ok, d)


# ----------------------------------------------------------------------------
# L13  negative control for datasets without core filtering (k = 0)
# ----------------------------------------------------------------------------
def check_L13(versions, k):
    if k > 0:
        return _res("L13 negative control (k = 0)", True, "dataset uses k > 0", status="not_applicable")
    a, b = versions["FS1"]["interactions"], versions["SFK"]["interactions"]
    d = dict(
        FS1_equals_SFK_all_columns=bool(
            a.sort_values("row_id").reset_index(drop=True).equals(b.sort_values("row_id").reset_index(drop=True))),
        train_FS1_equals_train_SF=set(a.loc[a["window"] == "train", "row_id"])
        == set(versions["SFP"]["interactions"].query("window == 'train'")["row_id"]),
        stratum2_empty=bool((b["stratum"] == 2).sum() == 0),
        note=("With k = 0 FS1 and SFK are identical and the train sets (hence base models) are "
              "identical. SFP may still differ: projection drops rows of entities without train "
              "history. That difference is the pure projection effect (the p = 0 control)."),
        SFP_projection_dropped_eval_rows=int(len(b[b["window"] != "train"])
                                             - len(versions["SFP"]["interactions"].query("window != 'train'"))),
    )
    ok = d["FS1_equals_SFK_all_columns"] and d["train_FS1_equals_train_SF"] and d["stratum2_empty"]
    return _res("L13 negative control (k = 0)", ok, d)


# ============================================================================
# Phase 2 (base models): L2, L3, L4, L5, L12, L13 (model part), L15
# ============================================================================
PRED_COLS = ["p1", "p2", "p4", "cos_ui", "n_u", "n_i", "sigma_u", "c_i"]


def check_L2(mset, train, fit, tune, val):
    tr, fi, tu = (set(x["row_id"].tolist()) for x in (train, fit, tune))
    vids = set(val["row_id"].tolist())
    d = dict(
        tune_subset_train=tu <= tr,
        fit_tune_disjoint=not (fi & tu),
        fit_union_tune_equals_train=(fi | tu) == tr,
        fit_before_tune=bool(len(tune) == 0 or fit["ts"].max() <= tune["ts"].min()),
        no_val_row_in_tuning=not ((fi | tu) & vids),
        tune_rows=len(tu), fit_rows=len(fi),
    )
    ok = all(v for v in d.values() if isinstance(v, bool))
    return _res(f"L2 inner tuning only inside train [{mset}]", ok, d)


def check_L3(mset, train, preds):
    tr = set(train["row_id"].tolist())
    d = {f: int(len(tr & set(df["row_id"].tolist()))) for f, df in preds.items()}
    return _res(f"L3 fit rows and predicted rows are disjoint [{mset}]", all(v == 0 for v in d.values()),
                {"overlap_rows": d})


def check_L4(mset, preds, prov, t_k, raw):
    held = set(raw.loc[raw["heldout"] != "", "row_id"].tolist())
    d = dict(train_max_ts_le_t_k=prov["train"]["ts_max"] <= t_k)
    for f, df in preds.items():
        if f.startswith("preds_cold_"):
            d[f"{f}_targets_are_heldout_rows"] = bool(set(df["row_id"].tolist()) <= held)
    d["note"] = "history beyond t_k exists only as reveal rows of held-out (C-hold) entities, by design"
    ok = all(v for v in d.values() if isinstance(v, bool))
    return _res(f"L4 history before t_k except C-hold reveal [{mset}]", ok, d)


def check_L5(mset, bs, train):
    ti = np.unique(train["item"].to_numpy())
    d = dict(vocabulary_items_equal_train_items=bool(np.array_equal(np.sort(bs.vocab_items), ti)),
             vocabulary_size=int(len(bs.p2.vectorizer.vocabulary_)))
    return _res(f"L5 TF-IDF vocabulary from train items only [{mset}]", d["vocabulary_items_equal_train_items"], d)


def check_L12(R, sfp_train_ids, sfp_val_ids, val, tol=1e-9):
    from manifest import hash_ids
    pv = R["preds"]["preds_val"]
    d = dict(SFP_train_equals_MSF_train=hash_ids(sfp_train_ids) == R["prov"]["train"]["row_ids_sha256"],
             SFP_val_subset_of_predicted=bool(np.isin(sfp_val_ids, pv["row_id"].to_numpy()).all()))
    # recompute the SFP rows on their own and compare (batch independence of predictions)
    sub = val[val["row_id"].isin(sfp_val_ids)]
    again = R["bs"].predict(sub[["row_id", "user", "item", "rating", "ts"]], R["train"])
    a = again.set_index("row_id")[PRED_COLS].sort_index()
    b = pv.set_index("row_id").loc[a.index, PRED_COLS]
    diff = float(np.nanmax(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float)))) if len(a) else 0.0
    d["max_abs_diff_SFP_rows_recomputed"] = diff
    d["identical_within_tol"] = diff <= tol
    ok = all(v for v in d.values() if isinstance(v, bool))
    return _res("L12 M-B preconditions (same train, same predictions and features for shared rows)", ok, d)


def check_L13_models(results, k_zero, tol=1e-9):
    if not k_zero:
        return _res("L13 negative control, models (k = 0)", True, "train sets differ (k > 0)", status="not_applicable")
    a, b = results["MFS"], results["MSF"]
    pa = a["preds"]["preds_val"].set_index("row_id").sort_index()
    pb = b["preds"]["preds_val"].set_index("row_id").loc[pa.index]
    diff = float(np.nanmax(np.abs(pa[PRED_COLS].to_numpy(dtype=float) - pb[PRED_COLS].to_numpy(dtype=float))))
    d = dict(same_train=a["prov"]["train"]["row_ids_sha256"] == b["prov"]["train"]["row_ids_sha256"],
             same_hyperparameters=a["prov"]["hyperparameters"] == b["prov"]["hyperparameters"],
             max_abs_diff_val_predictions=diff, within_tol=diff <= tol)
    ok = d["same_train"] and d["same_hyperparameters"] and d["within_tol"]
    return _res("L13 negative control, models (k = 0)", ok, d)


def check_L15(mset, odir):
    import json
    need = ["provenance.json", "hyperparams.json", "inner_tuning.json", "inner_grid.csv", "models.joblib"]
    present = {f: (odir / f).exists() for f in need}
    keys_ok = False
    if present["provenance.json"]:
        with open(odir / "provenance.json", encoding="utf-8") as f:
            p = json.load(f)
        keys_ok = all(k in p for k in ("train", "inner_fit", "tune_window", "fitted_objects", "predictions",
                                       "code_sha256", "seed"))
    ok = all(present.values()) and keys_ok
    return _res(f"L15 provenance recorded [{mset}]", ok, dict(files=present, provenance_keys=keys_ok),
                status=None if ok else "warn")
