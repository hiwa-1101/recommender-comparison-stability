"""
r1_replay.py
============
R1 (pre-registered 2026-12-11): Newcomer-Phase Replay with few-label safeguards.  Dev only.

Deployed combiner: cell C2 (model set MFS, meta-train = val-A strata 0+1, operational mode, fixed
legacy hyperparameters, the phase-3 multistart).  combiners.py is not modified.

1. Replay rows (no Q label).  Origins j = 1, 2, 3 (fixed; cost control).  Pseudo boundaries are the
   real row quantiles (0.70, 0.775, 0.85) shifted down by 0.075 j (as Z0).  For each j:
     pseudo-train = MFS train rows (FS1 train) with ts <= t_val(j)
     base models  = BaseSet(pseudo-train) with the MFS phase-2 hyperparameters (not re-tuned)
     replay rows  = non-held-out raw rows in (t_valB(j), t_test(j)] of NEWCOMER users (no raw event
                    <= t_valB(j)), predicted with history = pseudo-train (exactly how deployment rows
                    are predicted: history = train).  All replay labels are <= t_valB (checked).
2. V1 (zero label) = C2 meta-train + replay rows of the three origins, replay rows re-weighted so
   that their total weight equals the original meta-train's (rho = 1); reference (scaler, anchor)
   fitted on the weighted augmented set; same multistart.
3. Deployment groups on E_B (serving-time definable, raw history):
     Qn  rows of users with no raw event <= t_valB   (newcomers; PRIMARY)
     Qe  rows of users with >= 5 raw events <= t_val  (established; harm check)
     S2  stratum 2 (continuity with H1; not serving-time definable)
   Level error B = mean(y - y_hat).  Decomposition (diagnostic, uses Q labels):
     population part G_pop = mean r(group) - mean r(C2 meta-train rows), r = y - mu_item
       (mu_item from raw rows <= t_val, shrinkage M = 10)
     model part = B - G_pop.
4. Few-label layer on Qn (stream order (ts, row_id)), residual r = y - V1:
     prior (no Q label): leave-one-origin-out.  V1^{-j} = C2 meta-train + replay of the other two
       origins; c_j = mean(y - V1^{-j}) on replay rows of origin j.  m0 = mean_j c_j,
       tau^2 = max(var_j c_j, var of Z0 G_new over its six origins) (results/z0/<ds>.json),
       sigma^2 = pooled variance of the leave-one-out residuals,
       deff(n) = temporal design effect of the leave-one-out residual streams (overlapping
       windows of length n, stride 1, per origin, never across origins; weighted by the number of
       windows): Var(window mean) / (Var(e) / n).
     after n labels (c_hat = their mean residual):
       MAP_deff   a = (m0/tau^2 + c_hat/v) / (1/tau^2 + 1/v),  v = sigma^2 deff(n) / n
       MAP_nodeff same with v = sigma^2 / n                     (ablation)
     baselines: V1 (a = 0), prior only (a = m0), naive (a = c_hat), C2 + naive, oracle (a = c*).
   n in {8, 16, 32, 64, 128}.  Real deployment start: labels = first n, evaluation = the rest.
   Random starts: 200 contiguous label blocks, evaluation = all other Qn rows.
5. Decision rules
   R1-A (zero label, Qn):  A1 |B(V1)| <= 0.5 |B(C2)|;  A2 MSE(V1) < MSE(C2), user-bootstrap CI of
     the difference excludes 0;  A3 on Qe the upper CI of MSE(V1) - MSE(C2) <= 0.005.  PASS = all.
   R1-B (few labels, real start):  B1 for every n the upper CI of MSE(MAP_deff) - MSE(V1) <= 0.002;
     B2 MSE(MAP_deff) <= min(MSE(naive), MSE(prior)) at >= 3 of 5 n;
     B3 (deff ablation, random starts) mean MSE(MAP_deff) < mean MSE(MAP_nodeff) with the
     bootstrap-over-starts CI excluding 0, at >= 2 of n in {8, 16, 32}.

Usage:  python r1_replay.py --datasets amazon_video_games
Output: processed/<ds>/replay/replay_j{1,2,3}.parquet (cache), results/r1/<ds>/{r1_zero_label.csv,
        r1_decomposition.csv, r1_few_label_start.csv, r1_few_label_random.csv, r1_prior.json,
        decisions_R1.json, run_config.json}
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import combiners as C
import h1_analysis as H
from base_phase2 import COLS, BaseSet
from manifest import write_json
from meta_data import MetaData

ORIGINS = [1, 2, 3]
Q_VAL, Q_VALB, Q_TEST, STEP = 0.70, 0.775, 0.85, 0.075
EST_MIN, M_SHRINK, RHO = 5, 10, 1.0
NS = [8, 16, 32, 64, 128]
N_RAND, B_BOOT, SEED = 200, 1000, 42
A1_RATIO, A3_TOL, B1_TOL, B2_MIN, B3_MIN = 0.5, 0.005, 0.002, 3, 2
ARRAY_COLS = COLS + ["n_u", "n_i", "c_i", "sigma_u", "cos_ui", "p1", "p2", "p4"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def q_ts(ts_sorted, q):
    return int(ts_sorted[max(int(np.ceil(q * len(ts_sorted))) - 1, 0)])


def bounds(ts_sorted, j):
    s = STEP * j
    return dict(t_val=q_ts(ts_sorted, Q_VAL - s), t_valB=q_ts(ts_sorted, Q_VALB - s), t_test=q_ts(ts_sorted, Q_TEST - s))


# ----------------------------------------------------------------------------
def replay_rows(j, b, raw, first_ts, fs1_train, items, hp, cache):
    if cache.exists():
        return pd.read_parquet(cache)
    tr = fs1_train[fs1_train["ts"] <= b["t_val"]][COLS].reset_index(drop=True)
    W = raw[raw["heldout"] == ""]
    rows = W[(W["ts"] > b["t_valB"]) & (W["ts"] <= b["t_test"])]
    rows = rows[rows["user"].map(first_ts).to_numpy() > b["t_valB"]][COLS].reset_index(drop=True)
    log(f"   origin j={j}: pseudo-train {len(tr):,} rows | newcomer replay rows {len(rows):,}")
    bs = BaseSet(tr, items, hp)
    pr = bs.predict(rows, tr)
    pr["origin"] = j
    assert int(tr["ts"].max()) <= b["t_val"] and int(pr["ts"].max()) <= b["t_test"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    pr.to_parquet(cache, index=False)
    return pr


def fit(A_df, hp, w=None):
    A = MetaData.arrays(A_df)
    ref = H.fit_reference(A, w)
    return H.fit_cell(A, ref, hp, w=w, starts=H.point_starts())


def predict(model, df):
    out, _, _ = H.predict_cell(model, MetaData.arrays(df))
    return out["ARG"], out["anchor"]


def augmented(base_df, rep_list):
    rep = pd.concat(rep_list, ignore_index=True)
    df = pd.concat([base_df[ARRAY_COLS], rep[ARRAY_COLS]], ignore_index=True)
    w = np.r_[np.ones(len(base_df)), np.full(len(rep), RHO * len(base_df) / len(rep))]
    return df, w


# ----------------------------------------------------------------------------
def user_boot_diff(users, sq_a, sq_b, seed):
    """User-bootstrap CI of MSE_a - MSE_b on the same rows."""
    uu, inv = np.unique(users, return_inverse=True)
    U = len(uu)
    cnt = np.bincount(inv, minlength=U).astype(float)
    sa, sb = np.bincount(inv, weights=sq_a, minlength=U), np.bincount(inv, weights=sq_b, minlength=U)
    rng = np.random.default_rng(seed)
    d = np.empty(B_BOOT)
    for k in range(B_BOOT):
        m = np.bincount(rng.integers(0, U, U), minlength=U).astype(float)
        d[k] = (m @ sa - m @ sb) / (m @ cnt)
    est = float((sq_a.sum() - sq_b.sum()) / len(sq_a))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return est, float(lo), float(hi)


def deff_of(streams, n):
    num, den = 0.0, 0
    for e in streams:
        if len(e) <= n:
            continue
        cs = np.r_[0.0, np.cumsum(e)]
        means = (cs[n:] - cs[:-n]) / n
        k = len(means)
        num += k * (means.var(ddof=1) / (e.var(ddof=1) / n))
        den += k
    return num / den if den else np.nan


def run(name, processed, results, hp_from):
    t0 = time.time()
    pdir, out = processed / name, results / "r1" / name
    out.mkdir(parents=True, exist_ok=True)
    hp = C.load_legacy_config(results / "gating" / (hp_from or name) / "dev_cold" / "config.json")
    with open(pdir / "phase2" / "MFS" / "hyperparams.json", encoding="utf-8") as f:
        base_hp = json.load(f)["hp"]
    raw = pd.read_parquet(pdir / "raw" / "raw_clean.parquet")
    items = pd.read_parquet(pdir / "raw" / "items.parquet")
    fs1 = pd.read_parquet(pdir / "protocols" / "FS1" / "interactions.parquet")
    fs1_train = fs1[fs1["window"] == "train"]
    ts_sorted = np.sort(raw["ts"].to_numpy(np.int64))
    b0 = bounds(ts_sorted, 0)
    with open(pdir / "raw" / "boundaries.json", encoding="utf-8") as f:
        bb = json.load(f)["boundaries"]
    assert (b0["t_val"], b0["t_valB"]) == (bb["t_val"], bb["t_valB"]), "boundary rule differs from protocol"
    first_ts = raw.groupby("user")["ts"].min()

    # ---- replay rows ----
    rep = {}
    for j in ORIGINS:
        b = bounds(ts_sorted, j)
        rep[j] = replay_rows(j, b, raw, first_ts, fs1_train, items, base_hp, pdir / "replay" / f"replay_j{j}.parquet")
        if int(rep[j]["ts"].max()) > b0["t_valB"]:
            raise RuntimeError("leakage: a replay label is later than t_valB")

    # ---- meta-train, targets ----
    md, mdS = MetaData(processed, name, "MFS"), MetaData(processed, name, "MSF")
    A2 = md.meta_train((0, 1))
    A5 = mdS.meta_train((0, 1, 2))
    E = md.targets()["E_B"]
    ES = mdS.targets()["E_B"].set_index("row_id").loc[E["row_id"]].reset_index()
    y = E["rating"].to_numpy(float)
    users = E["user"].to_numpy()
    n_pre_val = raw[raw["ts"] <= b0["t_val"]].groupby("user").size()
    newc = E["user"].map(first_ts).to_numpy() > b0["t_valB"]
    est = E["user"].map(n_pre_val).fillna(0).to_numpy() >= EST_MIN
    G = {"Qn": newc, "Qe": est, "S2": (E["stratum"] == 2).to_numpy(), "all": np.ones(len(E), bool)}

    # ---- fits ----
    log("   fitting C2 (reproduction) ...")
    m2 = fit(A2, hp)
    p2, a2 = predict(m2, E)
    old = pd.read_parquet(results / "h1" / name / "cells_predictions_E_B.parquet", columns=["row_id", "C2|operational|ARG"])
    repro = float(np.abs(old.set_index("row_id").loc[E["row_id"], "C2|operational|ARG"].to_numpy() - p2).max())
    log(f"   C2 reproduction max |diff| vs phase 3: {repro:.2e}")
    log("   fitting C5 ...")
    m5 = fit(A5, hp)
    p5, _ = predict(m5, ES)
    log("   fitting V1 (C2 + replay, rho = 1) ...")
    Adf, w = augmented(A2, [rep[j] for j in ORIGINS])
    mv = fit(Adf, hp, w)
    pv, av = predict(mv, E)
    preds = {"anchor_C2": a2, "C2": p2, "C5": p5, "V1": pv, "anchor_V1": av}

    # ---- zero-label table and decomposition ----
    mu = float(raw.loc[raw["ts"] <= b0["t_val"], "rating"].mean())
    pre = raw[raw["ts"] <= b0["t_val"]]
    g = pre.groupby("item")["rating"].agg(["sum", "count"])
    mu_i = (g["sum"] + M_SHRINK * mu) / (g["count"] + M_SHRINK)
    r_item = lambda df: df["rating"].to_numpy(float) - mu_i.reindex(df["item"].to_numpy()).fillna(mu).to_numpy()  # noqa: E731
    ref_level = float(r_item(A2).mean())
    rE = r_item(E)
    zl, dec = [], []
    for gname, mk in G.items():
        gpop = float(rE[mk].mean() - ref_level)
        for meth, p in preds.items():
            e = y[mk] - p[mk]
            zl.append(dict(group=gname, method=meth, n=int(mk.sum()), MSE=float(np.mean(e ** 2)), B=float(e.mean())))
            dec.append(dict(group=gname, method=meth, B=float(e.mean()), G_pop=gpop, model_part=float(e.mean()) - gpop))
        for a_, b_ in (("V1", "C2"), ("V1", "C5"), ("V1", "anchor_C2")):
            est_, lo, hi = user_boot_diff(users[mk], (y[mk] - preds[a_][mk]) ** 2, (y[mk] - preds[b_][mk]) ** 2, SEED)
            zl.append(dict(group=gname, method=f"dMSE {a_}-{b_}", n=int(mk.sum()), MSE=est_, lo=lo, hi=hi))
    zl, dec = pd.DataFrame(zl), pd.DataFrame(dec)
    zl.to_csv(out / "r1_zero_label.csv", index=False)
    dec.to_csv(out / "r1_decomposition.csv", index=False)

    def get(gname, meth, col="MSE"):
        return zl[(zl.group == gname) & (zl.method == meth)].iloc[0][col]

    BV, BC = get("Qn", "V1", "B"), get("Qn", "C2", "B")
    dq = zl[(zl.group == "Qn") & (zl.method == "dMSE V1-C2")].iloc[0]
    de = zl[(zl.group == "Qe") & (zl.method == "dMSE V1-C2")].iloc[0]
    A1, A2ok, A3 = abs(BV) <= A1_RATIO * abs(BC), bool(dq["hi"] < 0), bool(de["hi"] <= A3_TOL)
    log(f"   R1-A: B(C2)={BC:+.3f} B(V1)={BV:+.3f} A1={A1} | dMSE(V1-C2) Qn {dq['MSE']:+.4f} "
        f"[{dq['lo']:+.4f},{dq['hi']:+.4f}] A2={A2ok} | Qe upper {de['hi']:+.4f} A3={A3}")

    # ---- prior from leave-one-origin-out ----
    c_j, streams, pooled = {}, [], []
    for j in ORIGINS:
        df_j, w_j = augmented(A2, [rep[k] for k in ORIGINS if k != j])
        mj = fit(df_j, hp, w_j)
        rj = rep[j].sort_values(["ts", "row_id"], kind="mergesort")
        pj, _ = predict(mj, rj)
        e = rj["rating"].to_numpy(float) - pj
        c_j[j] = float(e.mean())
        streams.append(e - e.mean())
        pooled.append(e - e.mean())
        log(f"   leave-out origin {j}: c_j = {c_j[j]:+.3f}")
    cj = np.array(list(c_j.values()))
    m0 = float(cj.mean())
    tau2_loo = float(cj.var(ddof=1))
    z0f = results / "z0" / f"{name}.json"
    tau2_z0 = np.nan
    if z0f.exists():
        with open(z0f, encoding="utf-8") as f:
            zr = json.load(f)
        tau2_z0 = float(np.var([r["G_new"] for r in zr if r["j"] >= 1], ddof=1))
    tau2 = float(np.nanmax([tau2_loo, tau2_z0]))
    sigma2 = float(np.concatenate(pooled).var(ddof=1))
    deff = {n: float(deff_of(streams, n)) for n in NS}
    write_json(dict(c_j=c_j, m0=m0, tau2=tau2, tau2_loo=tau2_loo, tau2_z0=tau2_z0, sigma2=sigma2, deff=deff),
               out / "r1_prior.json")
    log(f"   prior m0={m0:+.3f} tau={np.sqrt(tau2):.3f} sigma={np.sqrt(sigma2):.3f} deff={ {n: round(v, 2) for n, v in deff.items()} }")

    # ---- few-label layer on the Qn stream ----
    q = E[newc].assign(V1=pv[newc], C2=p2[newc]).sort_values(["ts", "row_id"], kind="mergesort").reset_index(drop=True)
    rv = q["rating"].to_numpy(float) - q["V1"].to_numpy()
    rc = q["rating"].to_numpy(float) - q["C2"].to_numpy()
    uq = q["user"].to_numpy()
    N = len(q)

    def levels(lab, n):
        ch = float(rv[lab].mean())
        v_d, v_n = sigma2 * deff[n] / n, sigma2 / n
        map_ = lambda v: (m0 / tau2 + ch / v) / (1 / tau2 + 1 / v)  # noqa: E731
        return {"V1": 0.0, "prior": m0, "naive": ch, "MAP_nodeff": map_(v_n), "MAP_deff": map_(v_d)}

    start_rows, rand_rows = [], []
    rng = np.random.default_rng(SEED + 5)
    for n in NS:
        lab = np.arange(n)
        ev = np.arange(n, N)
        lv = levels(lab, n)
        lv["oracle"] = float(rv[ev].mean())
        sq = {k: (rv[ev] - a) ** 2 for k, a in lv.items()}
        sq["C2"] = rc[ev] ** 2
        sq["C2_naive"] = (rc[ev] - rc[lab].mean()) ** 2
        for k, s in sq.items():
            r_ = dict(n=n, method=k, level=lv.get(k, np.nan), MSE=float(s.mean()))
            if k != "MAP_deff":
                est_, lo, hi = user_boot_diff(uq[ev], sq["MAP_deff"], s, SEED + n)
                r_.update(dMSE_MAPdeff_minus=est_, lo=lo, hi=hi)
            start_rows.append(r_)
        for b_ in range(N_RAND):
            s0 = int(rng.integers(0, N - n + 1))
            labr = np.arange(s0, s0 + n)
            mask = np.ones(N, bool)
            mask[labr] = False
            lvr = levels(labr, n)
            lvr["oracle"] = float(rv[mask].mean())
            for k, a in lvr.items():
                rand_rows.append(dict(n=n, start=b_, method=k, MSE=float(np.mean((rv[mask] - a) ** 2))))
    st, rr = pd.DataFrame(start_rows), pd.DataFrame(rand_rows)
    st.to_csv(out / "r1_few_label_start.csv", index=False)
    rr.to_csv(out / "r1_few_label_random.csv", index=False)

    # ---- R1-B decisions ----
    def sv(n, k, c="MSE"):
        return st[(st.n == n) & (st.method == k)].iloc[0][c]

    B1 = all(sv(n, "V1", "hi") <= B1_TOL for n in NS)            # MSE(MAP_deff) - MSE(V1)
    B2 = sum(sv(n, "MAP_deff") <= min(sv(n, "naive"), sv(n, "prior")) for n in NS) >= B2_MIN
    b3 = {}
    for n in (8, 16, 32):
        a_ = rr[(rr.n == n) & (rr.method == "MAP_deff")].sort_values("start")["MSE"].to_numpy()
        b_ = rr[(rr.n == n) & (rr.method == "MAP_nodeff")].sort_values("start")["MSE"].to_numpy()
        d = a_ - b_
        bs_ = [rng.choice(d, len(d)).mean() for _ in range(B_BOOT)]
        lo, hi = np.percentile(bs_, [2.5, 97.5])
        b3[n] = dict(mean_diff=float(d.mean()), lo=float(lo), hi=float(hi), ok=bool(hi < 0))
    B3 = sum(v["ok"] for v in b3.values()) >= B3_MIN
    dec_all = dict(dataset=name, C2_reproduction_max_diff=repro,
                   R1A=dict(B_C2=BC, B_V1=BV, A1=bool(A1), A2=A2ok, A3=A3, PASS=bool(A1 and A2ok and A3),
                            dMSE_Qn=dict(est=float(dq["MSE"]), lo=float(dq["lo"]), hi=float(dq["hi"])),
                            dMSE_Qe_upper=float(de["hi"])),
                   R1B=dict(B1=bool(B1), B2=bool(B2), B3=bool(B3), B3_detail=b3, PASS=bool(B1 and B2 and B3)),
                   prior=dict(m0=m0, tau2=tau2, sigma2=sigma2, deff=deff))
    write_json(dec_all, out / "decisions_R1.json")
    write_json(dict(origins=ORIGINS, step=STEP, rho=RHO, ns=NS, n_random=N_RAND, B=B_BOOT, seed=SEED,
                    est_min=EST_MIN, shrink_M=M_SHRINK, hp_from=hp_from or name, base_hp=base_hp,
                    n_replay={j: int(len(rep[j])) for j in ORIGINS}, n_meta_train_C2=int(len(A2)),
                    elapsed_s=round(time.time() - t0, 1)), out / "run_config.json")
    log(f"   R1-A PASS={dec_all['R1A']['PASS']} | R1-B B1={B1} B2={B2} B3={B3} PASS={dec_all['R1B']['PASS']}")
    log(f"   saved to {out} ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", default=["amazon_video_games"])
    ap.add_argument("--hp-from", default=None)
    a = ap.parse_args()
    for ds in a.datasets:
        log(f"=== {ds} ===")
        run(ds, Path(a.processed), Path(a.results), a.hp_from)


if __name__ == "__main__":
    sys.exit(main())
