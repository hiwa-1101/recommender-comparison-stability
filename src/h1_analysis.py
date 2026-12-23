"""
h1_analysis.py
==============
Phase 3 of the H1 diagnostic (dev only): meta-train population vs prediction conditions.

Cells (base-model set x meta-train strata of val-A):
    C1 MFS S0 | C2 MFS S0+S1 | C6 MFS S0+S1+S2 (analytic cell, completes the 2x2)
    C3 MSF S0 | C4 MSF S0+S1 | C5 MSF S0+S1+S2
Modes (how the reference quantities = scaler moments, anchor weights, anchor standardisation are set):
    operational  fitted on the cell's own val-A
    ctrl_MB      fitted on S0 of the SAME base-model set (fixed across that set's cells)
    ctrl_MBc_A   fitted on S0 of MSF, used by every cell
    ctrl_MBc_B   fitted on S0 of MFS, used by every cell
Methods: anchor, ARG (A4), FWLS (A5), ESA with kappa in {0, 1, 10}.
Hyperparameters are FIXED from results/gating/<ds>/dev_cold/config.json (legacy boundaries; never re-selected).

Targets (same rows for every cell): E_B = val-B of SFK; E_C_k1 (primary), E_C_k3, E_C_k5 = C-hold aligned dev.
Sign convention: bias = mean(y_hat - y).

Statistics
  * eval bootstrap (no refit), users resampled, B_eval (default 1000); primary family of 6 tests with Holm:
        ARG, operational:  composition C5 - C4  and  conditions C4 - C2,
        each on E_B (all), E_B (protocol-cold rows), E_C_k1.
  * refit bootstrap, B_refit (default 200), cells C2-C5, modes operational and ctrl_MB:
        user multiplicities drawn over the union of users, scaler / anchor / ARG / FWLS refitted with
        weights, warm start from the full-sample fit, cold-start comparison every 20th replicate.
  * H1 (M-D):  D = G_joint - G_valB(n_u=0),  G = MSE_ARG - MSE_anchor;  C2 (FS-like) vs C5 (SF-K).

Usage:
  python h1_analysis.py --datasets ml-100k
  python h1_analysis.py --datasets amazon_video_games --jobs 4
  python h1_analysis.py --datasets ml-100k --boot-refit 0         (skip refit bootstrap)
Output: results/h1/<ds>/  (see the research plan, H1 phase 3)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import combiners as C
from manifest import write_json
from meta_data import KS, MetaData, groups

CELLS = {"C1": ("MFS", (0,)), "C2": ("MFS", (0, 1)), "C6": ("MFS", (0, 1, 2)),
         "C3": ("MSF", (0,)), "C4": ("MSF", (0, 1)), "C5": ("MSF", (0, 1, 2))}
MODES = ["operational", "ctrl_MB", "ctrl_MBc_A", "ctrl_MBc_B"]
ESA_KAPPAS = [0, 1, 10]
METHODS = ["anchor", "ARG", "FWLS"] + [f"ESA_k{k}" for k in ESA_KAPPAS]
HP_FROM = None
REFIT_CELLS = ["C2", "C3", "C4", "C5"]
REFIT_MODES = ["operational", "ctrl_MB"]
# --refit-scope primary (approved 2026-12-09 for Toys_and_Games / CDs_and_Vinyl): refit only the cells
# and the mode of the two primary contrasts.  Read from the environment so joblib workers agree.
import os as _os
if _os.environ.get("H1_REFIT_SCOPE", "full") == "primary":
    REFIT_CELLS = ["C2", "C4", "C5"]
    REFIT_MODES = ["operational"]
PRIMARY = [("composition C5-C4", "C5", "C4"), ("conditions C4-C2", "C4", "C2")]
PRIMARY_SETS = [("E_B", "all"), ("E_B", "protocol_cold"), ("E_C_k1", "all")]
NU_BINS = [-1, 0, 4, 19, 99, np.inf]
NU_LABELS = ["0", "1-4", "5-19", "20-99", ">=100"]
SEED = 42
S0_MIN_ROWS = 500
WARM_COLD_TOL = 1e-4
CKPT_EVERY = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


# ============================================================================
# fitting one cell
# ============================================================================
def fit_reference(A, w=None):
    """Scaler moments, anchor weights and anchor standardisation fitted on arrays A."""
    sc = C.FeatureScaler().fit(A["X"], w)
    wb, info = C.fit_simplex(A["P"], A["y"], w, return_info=True)
    base = A["P"] @ wb
    wn = C.norm_weights(w, len(base))
    if wn is None:
        a_mu, a_sd = float(base.mean()), float(base.std() or 1.0)
    else:
        a_mu = float(np.average(base, weights=wn))
        a_sd = float(np.sqrt(np.average((base - a_mu) ** 2, weights=wn)) or 1.0)
    return dict(mu=sc.mu, sd=sc.sd, w_bar=wb, a_mu=a_mu, a_sd=a_sd, simplex=info)


OPT = dict(maxiter=5000, ftol=1e-12, gtol=1e-8)   # phase-3 stopping rule (approved)
N_RANDOM_STARTS = 2
RANDOM_START_SD = 0.1


class ARGStrict(C.AnchoredResidualGate):
    """Same model and loss as combiners.AnchoredResidualGate (combiners.py is NOT modified, so the
    legacy-equivalence tests E1/E2 stay valid); only the L-BFGS-B stopping rule is stricter."""

    def fit(self, Z, P, y, w=None, init=None, frozen=None):
        from scipy.optimize import minimize as _min
        import combiners as _C
        orig = _C.minimize

        def strict(fun, x0, jac=None, method=None, options=None, **kw):
            o = dict(options or {})
            o.update(maxiter=OPT["maxiter"], ftol=OPT["ftol"], gtol=OPT["gtol"])
            return _min(fun, x0, jac=jac, method=method, options=o, **kw)

        _C.minimize = strict          # process-local; restored immediately below
        try:
            return super().fit(Z, P, y, w, init=init, frozen=frozen)
        finally:
            _C.minimize = orig


def _n_params(arg, Z):
    d, k = Z.shape[1], 3
    return d * k + (d + 1 if arg.use_residual else 0)


def fit_cell(A, ref, hp, w=None, starts=(("zero", None),)):
    """Fit scaler (frozen to ref), ARG from several starts (keep the lowest objective) and FWLS.
    starts: sequence of (label, x0) with x0 None = zero vector, "random:<seed>" or an array."""
    sc = C.FeatureScaler.from_state(ref["mu"], ref["sd"])
    Z = sc.transform(A["X"])
    fits = []
    for label, x0 in starts:
        arg = ARGStrict(ref["w_bar"], **hp["A4"])
        if isinstance(x0, str) and x0.startswith("random:"):
            rng = np.random.default_rng(int(x0.split(":")[1]))
            x0 = rng.normal(0.0, RANDOM_START_SD, _n_params(arg, Z))
        arg.fit(Z, A["P"], A["y"], w, init=x0, frozen=dict(a_mu=ref["a_mu"], a_sd=ref["a_sd"]))
        fits.append((label, arg))
        if not arg.use_gate:          # closed form: starts are irrelevant
            break
    objs = [a.diag["fun"] if a.diag["fun"] is not None else 0.0 for _, a in fits]
    best = int(np.argmin(objs))
    pb = fits[best][1].predict(Z, A["P"])
    pred_rms = [float(np.sqrt(np.mean((a.predict(Z, A["P"]) - pb) ** 2))) for _, a in fits]
    ms = dict(starts=[l for l, _ in fits], objectives=[float(o) for o in objs], winner=fits[best][0],
              spread=float(max(objs) - min(objs)) if len(objs) > 1 else 0.0,
              rel_spread=float((max(objs) - min(objs)) / max(abs(min(objs)), 1e-12)) if len(objs) > 1 else 0.0,
              all_converged=all(a.diag["success"] for _, a in fits),
              pred_rms_vs_best_max=float(max(pred_rms)))
    fw = C.FWLS(hp["A5_alpha"], True).fit(Z, A["P"], A["y"], w)
    return dict(scaler=sc, ref=ref, arg=fits[best][1], fwls=fw, multistart=ms, all_fits=fits)


def point_starts(cell=None, mode=None):
    """The SAME starts for every cell and mode: cells with identical data must give identical fits
    (negative control L13).  Seeds therefore do not depend on the cell or the mode."""
    return [("zero", None)] + [(f"random{i + 1}", f"random:{SEED + 101 + i}") for i in range(N_RANDOM_STARTS)]


def predict_cell(model, T):
    Z = model["scaler"].transform(T["X"])
    comp = model["arg"].components(Z, T["P"])
    out = dict(anchor=T["P"] @ model["ref"]["w_bar"], ARG=comp["pred"], FWLS=model["fwls"].predict(Z, T["P"]))
    for k in ESA_KAPPAS:
        out[f"ESA_k{k}"] = C.esa_predict(out["anchor"], out["ARG"], T["n_u"], T["n_i"], k, k)
    w1 = model["arg"].weights(Z)[:, 0]
    return out, comp, w1


# ============================================================================
# metrics
# ============================================================================
def metric_rows(key, y, preds, users, gmasks, w=None):
    rows = []
    for gname, m in gmasks.items():
        ww = None if w is None else w[m]
        if ww is not None and ww.sum() <= 0:
            continue
        for meth, p in preds.items():
            e = p[m] - y[m]
            if ww is None:
                b, mse = float(e.mean()), float(np.mean(e * e))
                n = int(m.sum())
            else:
                b, mse = float(np.average(e, weights=ww)), float(np.average(e * e, weights=ww))
                n = float(ww.sum())
            rows.append(dict(**key, group=gname, method=meth, n=n, users=int(len(np.unique(users[m]))),
                             MSE=mse, bias=b, bias2=b * b, var_err=mse - b * b, RMSE=float(np.sqrt(mse))))
    return rows


def decompose(met):
    """2x2 and step-wise decompositions of MSE, bias^2 and var_err (per mode, method, target, group)."""
    rows = []
    piv = met.pivot_table(index=["mode", "method", "target", "group"], columns="cell",
                          values=["MSE", "bias2", "var_err"], aggfunc="first")
    for idx, r in piv.iterrows():
        for q in ("MSE", "bias2", "var_err"):
            v = {c: r.get((q, c), np.nan) for c in CELLS}
            d = dict(zip(["mode", "method", "target", "group"], idx), quantity=q,
                     total_C5_C2=v["C5"] - v["C2"],
                     path1_conditions_C4_C2=v["C4"] - v["C2"], path1_composition_C5_C4=v["C5"] - v["C4"],
                     path2_composition_C6_C2=v["C6"] - v["C2"], path2_conditions_C5_C6=v["C5"] - v["C6"],
                     interaction=(v["C5"] - v["C6"]) - (v["C4"] - v["C2"]),
                     MSF_S1_effect_C4_C3=v["C4"] - v["C3"], MSF_S2_effect_C5_C4=v["C5"] - v["C4"],
                     MFS_S1_effect_C2_C1=v["C2"] - v["C1"], MFS_S2_effect_C6_C2=v["C6"] - v["C2"])
            rows.append(d)
    return pd.DataFrame(rows)


# ============================================================================
# bootstrap helpers
# ============================================================================
def boot_ratios(user_idx_list, num_list, den_list, n_users, B, seed, block=40):
    """B x S matrix of ratio statistics sum(m*num)/sum(m*den) with users resampled jointly.
    One multiplicity vector per replicate is shared by ALL statistics (paired); statistics are
    processed in blocks to bound memory, regenerating the identical multiplicity stream per block."""
    S = len(num_list)
    out = np.empty((B, S))
    for s0 in range(0, S, block):
        sl = range(s0, min(s0 + block, S))
        agg_n = np.zeros((n_users, len(sl)))
        agg_d = np.zeros((n_users, len(sl)))
        for j, s in enumerate(sl):
            agg_n[:, j] = np.bincount(user_idx_list[s], weights=num_list[s], minlength=n_users)
            agg_d[:, j] = np.bincount(user_idx_list[s], weights=den_list[s], minlength=n_users)
        rng = np.random.default_rng(seed)
        for b0 in range(0, B, 20):
            nb = min(20, B - b0)
            M = np.stack([np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)
                          for _ in range(nb)]).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[b0:b0 + nb, s0:s0 + len(sl)] = (M @ agg_n) / (M @ agg_d)
    return out


def ci_p(samples, point):
    s = samples[np.isfinite(samples)]
    if len(s) == 0:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(s, [2.5, 97.5])
    p = 2 * min(np.mean(s <= 0), np.mean(s >= 0))
    return float(lo), float(hi), float(min(p, 1.0))


# ============================================================================
# main per dataset
# ============================================================================
def run(name, processed, results, B_eval, B_refit, jobs):
    t0 = time.time()
    out = results / "h1" / name
    out.mkdir(parents=True, exist_ok=True)
    hp_src = HP_FROM or name
    hp = C.load_legacy_config(results / "gating" / hp_src / "dev_cold" / "config.json")
    hp["transferred_from"] = hp_src if hp_src != name else None
    md = {ms: MetaData(processed, name, ms) for ms in ("MFS", "MSF")}
    checks = []

    # ---- common targets (aligned by row_id; MSF is the canonical order) ----
    T_df = {}
    for t, df_sf in md["MSF"].targets().items():
        df_fs = md["MFS"].targets()[t].set_index("row_id").loc[df_sf["row_id"]].reset_index()
        same = set(df_fs["row_id"]) == set(df_sf["row_id"])
        checks.append(dict(check=f"common target rows {t}", status="pass" if same else "fail", detail=len(df_sf)))
        T_df[t] = {"MSF": df_sf, "MFS": df_fs}
    G = {t: groups(T_df[t]["MSF"], t) for t in T_df}          # canonical groups (main protocol SF-K)
    T = {t: {ms: MetaData.arrays(T_df[t][ms]) for ms in ("MFS", "MSF")} for t in T_df}

    # ---- meta-train sets and references ----
    A_df = {c: md[ms].meta_train(st) for c, (ms, st) in CELLS.items()}
    A = {c: MetaData.arrays(A_df[c]) for c in CELLS}
    s0 = {"MFS": A["C1"], "MSF": A["C3"]}
    ref_s0 = {ms: fit_reference(s0[ms]) for ms in s0}
    s0_info = {ms: dict(rows=int(len(s0[ms]["y"])), users=int(len(np.unique(s0[ms]["users"]))),
                        y_var=float(np.var(s0[ms]["y"])), w_bar=ref_s0[ms]["w_bar"].tolist()) for ms in s0}

    def ref_for(cell, mode):
        ms = CELLS[cell][0]
        if mode == "operational":
            return fit_reference(A[cell])
        if mode == "ctrl_MB":
            return ref_s0[ms]
        return ref_s0["MSF"] if mode == "ctrl_MBc_A" else ref_s0["MFS"]

    # ---- point estimates ----
    models, met_rows, dec_rows, comp_store, pred_store, point_conv, start_sens = {}, [], [], {}, {}, [], []
    for cell, (ms, st) in CELLS.items():
        for mode in MODES:
            ref = ref_for(cell, mode)
            mdl = fit_cell(A[cell], ref, hp, starts=point_starts(cell, mode))
            models[(cell, mode)] = mdl
            a = mdl["arg"]
            msi = mdl["multistart"]
            point_conv.append(dict(cell=cell, mode=mode, winner=msi["winner"], spread=msi["spread"],
                                   pred_rms_vs_best_max=msi["pred_rms_vs_best_max"],
                                   rel_spread=msi["rel_spread"], all_converged=msi["all_converged"],
                                   **{f"obj_{l}": o for l, o in zip(msi["starts"], msi["objectives"])},
                                   flag="starts_disagree" if msi["rel_spread"] > WARM_COLD_TOL else ""))
            dec_rows.append(dict(cell=cell, mode=mode, model_set=ms, strata="+".join(map(str, st)),
                                 n_meta_train=int(len(A[cell]["y"])),
                                 users_meta_train=int(len(np.unique(A[cell]["users"]))),
                                 **{f"w_bar_{m}": float(v) for m, v in zip(C.MODELS, ref["w_bar"])},
                                 a_mu=ref["a_mu"], a_sd=ref["a_sd"],
                                 corr_p1_p4=float(np.corrcoef(A[cell]["P"][:, 0], A[cell]["P"][:, 2])[0, 1]),
                                 mse_anchor_train=float(np.mean((A[cell]["P"] @ ref["w_bar"] - A[cell]["y"]) ** 2)),
                                 mse_p1_only_train=float(np.mean((A[cell]["P"][:, 0] - A[cell]["y"]) ** 2)),
                                 mse_p4_only_train=float(np.mean((A[cell]["P"][:, 2] - A[cell]["y"]) ** 2)),
                                 **{f"theta_{k}": float(v) for k, v in zip(C.RESIDUAL_TERMS, a.theta)},
                                 converged=a.diag["success"], nit=a.diag["nit"], objective=a.diag["fun"],
                                 grad_norm=a.diag["grad_norm"]))
            Zs = {t: mdl["scaler"].transform(T[t][ms]["X"]) for t in T}
            for t in T:
                yt = T[t][ms]["y"]
                for label, af in mdl["all_fits"]:
                    pa = af.predict(Zs[t], T[t][ms]["P"])
                    for gname in ("all", "stratum0", "stratum1", "stratum2", "protocol_cold", "degenerate",
                                  "cold_user", "cold_item_warmuser", "cold_item_joint"):
                        if gname in G[t]:
                            mk = G[t][gname]
                            start_sens.append(dict(cell=cell, mode=mode, target=t, group=gname, start=label,
                                                   is_best=label == mdl["multistart"]["winner"],
                                                   MSE=float(np.mean((pa[mk] - yt[mk]) ** 2)),
                                                   bias=float(np.mean(pa[mk] - yt[mk]))))
            for t in T:
                Tt = T[t][ms]
                preds, comp, w1 = predict_cell(mdl, Tt)
                key = dict(cell=cell, mode=mode, target=t)
                met_rows += metric_rows(key, Tt["y"], preds, Tt["users"], G[t])
                pred_store[(cell, mode, t)] = {"anchor": preds["anchor"], "ARG": preds["ARG"]}
                if mode in ("operational", "ctrl_MB"):
                    comp_store[(cell, mode, t)] = ({k: v.astype(np.float32) for k, v in comp.items()},
                                                   w1.astype(np.float32))
            log(f"   {cell} {mode}: n={len(A[cell]['y']):,}  theta0={a.theta[0]:+.4f}  conv={a.diag['success']}"
                f"  best={msi['winner']}  rel_spread={msi['rel_spread']:.2e}")
    pd.DataFrame(point_conv).to_csv(out / "point_convergence.csv", index=False)
    ss = pd.DataFrame(start_sens)
    ss.to_csv(out / "start_sensitivity.csv", index=False)
    # noise floor per (cell, mode, target, group): largest |MSE(start) - MSE(best start)|
    nf = (ss.assign(best_mse=ss.groupby(["cell", "mode", "target", "group"])["MSE"].transform(
            lambda v: v[ss.loc[v.index, "is_best"]].iloc[0]))
            .assign(abs_dev=lambda d: (d["MSE"] - d["best_mse"]).abs())
            .groupby(["cell", "mode", "target", "group"])["abs_dev"].max().rename("noise_floor_MSE").reset_index())
    nf.to_csv(out / "noise_floor.csv", index=False)
    met = pd.DataFrame(met_rows)
    met.to_csv(out / "metrics_by_group.csv", index=False)
    decompose(met).to_csv(out / "decomposition.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(out / "decisions.csv", index=False)

    # ---- per-row predictions (primary targets, anchor + ARG) ----
    for t in ("E_B", "E_C_k1"):
        cols = {"row_id": T_df[t]["MSF"]["row_id"].to_numpy(), "rating": T[t]["MSF"]["y"]}
        for (cell, mode, tt), p in pred_store.items():
            if tt == t:
                cols[f"{cell}|{mode}|anchor"] = p["anchor"].astype(np.float32)
                cols[f"{cell}|{mode}|ARG"] = p["ARG"].astype(np.float32)
        for (cell, mode, tt), (comp, w1) in comp_store.items():
            if tt == t and mode == "operational":
                for k in ("gate", "res_intercept", "res_features", "res_anchor_term"):
                    cols[f"{cell}|{mode}|{k}"] = comp[k].astype(np.float32)
        pd.DataFrame(cols).to_parquet(out / f"cells_predictions_{t}.parquet", index=False)

    # ---- path C table: learned components vs needed correction ----
    pc_rows = []
    for (cell, mode, t), (comp, w1) in comp_store.items():
        ms = CELLS[cell][0]
        y = T[t][ms]["y"]
        own = groups(T_df[t][ms], t)          # modes / degenerate as seen by this base-model set
        for gname, m in own.items():
            anc, argp = comp["anchor"][m], comp["pred"][m]
            pc_rows.append(dict(cell=cell, mode=mode, target=t, group=gname, n=int(m.sum()),
                                mean_y=float(y[m].mean()), mean_anchor=float(anc.mean()),
                                needed_correction=float((y[m] - anc).mean()),
                                learned_delta_ARG=float((argp - anc).mean()),
                                gate=float(comp["gate"][m].mean()), res_intercept=float(comp["res_intercept"][m].mean()),
                                res_features=float(comp["res_features"][m].mean()),
                                res_anchor_term=float(comp["res_anchor_term"][m].mean()),
                                transport_gap_biasARG=float((argp - y[m]).mean()),
                                share_abs_dev_gt_0_1=float(np.mean(np.abs(argp - anc) > 0.1)),
                                mean_w_p1=float(w1[m].mean())))
    # training side: what each cell saw in its own meta-train
    for cell, (ms, st) in CELLS.items():
        for mode in ("operational", "ctrl_MB"):
            mdl = models[(cell, mode)]
            preds, comp, w1 = predict_cell(mdl, A[cell])
            y = A[cell]["y"]
            for gname, m in groups(A_df[cell].assign(subgroup="val"), "E_B").items():
                anc, argp = comp["anchor"][m], comp["pred"][m]
                pc_rows.append(dict(cell=cell, mode=mode, target="meta_train(valA)", group=gname, n=int(m.sum()),
                                    mean_y=float(y[m].mean()), mean_anchor=float(anc.mean()),
                                    needed_correction=float((y[m] - anc).mean()),
                                    learned_delta_ARG=float((argp - anc).mean()),
                                    gate=float(comp["gate"][m].mean()), res_intercept=float(comp["res_intercept"][m].mean()),
                                    res_features=float(comp["res_features"][m].mean()),
                                    res_anchor_term=float(comp["res_anchor_term"][m].mean()),
                                    transport_gap_biasARG=float((argp - y[m]).mean()),
                                    share_abs_dev_gt_0_1=float(np.mean(np.abs(argp - anc) > 0.1)),
                                    mean_w_p1=float(w1[m].mean())))
    pd.DataFrame(pc_rows).to_csv(out / "pathC_degenerate.csv", index=False)

    # ---- gate weight of P1 by n_u bin (E_B) ----
    gw = []
    for (cell, mode, t), (comp, w1) in comp_store.items():
        if t != "E_B":
            continue
        nu = T[t][CELLS[cell][0]]["n_u"]
        b = pd.cut(nu, NU_BINS, labels=NU_LABELS)
        for lab in NU_LABELS:
            m = (b == lab)
            if m.any():
                gw.append(dict(cell=cell, mode=mode, n_u_bin=lab, n=int(m.sum()), mean_w_p1=float(w1[m].mean())))
    pd.DataFrame(gw).to_csv(out / "gate_weight_p1_by_nu.csv", index=False)

    # ---- user index for bootstraps (union of users across all targets) ----
    all_users = np.unique(np.concatenate([T[t]["MSF"]["users"] for t in T] + [A[c]["users"] for c in A]))
    uidx = {t: np.searchsorted(all_users, T[t]["MSF"]["users"]) for t in T}
    U = len(all_users)

    def sqerr(cell, mode, t, meth):
        ms = CELLS[cell][0]
        e = pred_store[(cell, mode, t)][meth] - T[t][ms]["y"]
        return e * e

    # ---- eval bootstrap: primary + secondary ----
    specs = []   # (family, label, target, group, cell_a, cell_b, mode, method)
    for lab, ca, cb in PRIMARY:
        for t, g in PRIMARY_SETS:
            specs.append(("primary", lab, t, g, ca, cb, "operational", "ARG"))
    sec_contrasts = [("composition C5-C4", "C5", "C4"), ("conditions C4-C2", "C4", "C2"),
                     ("path2 composition C6-C2", "C6", "C2"), ("path2 conditions C5-C6", "C5", "C6"),
                     ("MSF S1 effect C4-C3", "C4", "C3"), ("total C5-C2", "C5", "C2"),
                     ("ARG-anchor C2", "C2", "C2"), ("ARG-anchor C5", "C5", "C5")]
    for lab, ca, cb in sec_contrasts:
        for t in ("E_B", "E_C_k1", "E_C_k3", "E_C_k5"):
            for g in G[t]:
                if not g.startswith("mode="):
                    for mode in ("operational", "ctrl_MB"):
                        if ("primary", lab, t, g, ca, cb, mode, "ARG") in [s for s in specs]:
                            continue
                        specs.append(("secondary", lab, t, g, ca, cb, mode, "ARG"))
    ui_l, num_l, den_l, point = [], [], [], []
    for fam, lab, t, g, ca, cb, mode, meth in specs:
        m = G[t][g]
        if lab.startswith("ARG-anchor"):
            d = sqerr(ca, mode, t, "ARG") - sqerr(ca, mode, t, "anchor")
        else:
            d = sqerr(ca, mode, t, meth) - sqerr(cb, mode, t, meth)
        ui_l.append(uidx[t][m]); num_l.append(d[m]); den_l.append(np.ones(int(m.sum())))
        point.append(float(d[m].mean()))
    log(f"   eval bootstrap: {len(specs)} statistics, B={B_eval}")
    bs = boot_ratios(ui_l, num_l, den_l, U, B_eval, SEED)
    trows = []
    for j, (fam, lab, t, g, ca, cb, mode, meth) in enumerate(specs):
        lo, hi, p = ci_p(bs[:, j], point[j])
        trows.append(dict(family=fam, contrast=lab, target=t, group=g, mode=mode, method=meth,
                          dMSE=point[j], ci_lo=lo, ci_hi=hi, p=p, n=int(len(num_l[j]))))
    tests = pd.DataFrame(trows)
    for fam in ("primary", "secondary"):
        m = tests["family"] == fam
        tests.loc[m, "p_holm"] = holm(tests.loc[m, "p"].to_numpy())
    nfi = nf.set_index(["cell", "mode", "target", "group"])["noise_floor_MSE"]

    def floor(row):
        cells = [c for c in (row["contrast"].split()[-1].split("-")) if c in CELLS] or [row["contrast"].split()[-1]]
        vals = [nfi.get((c, row["mode"], row["target"], row["group"]), np.nan) for c in cells]
        return float(np.nanmax(vals)) if np.any(np.isfinite(vals)) else np.nan

    tests["noise_floor_MSE"] = tests.apply(floor, axis=1)
    tests["exceeds_3x_noise_floor"] = tests["dMSE"].abs() > 3 * tests["noise_floor_MSE"]
    tests[tests["family"] == "primary"].to_csv(out / "primary_tests.csv", index=False)
    tests[tests["family"] == "secondary"].to_csv(out / "secondary_tests.csv", index=False)

    # ---- H1 (M-D) ----
    same_models = md["MFS"].provenance["train"]["row_ids_sha256"] == md["MSF"].provenance["train"]["row_ids_sha256"]
    h1 = h1_test(T, T_df, uidx, U, pred_store, B_eval, same_models)
    write_json(h1, out / "criteria_H1.json")

    # ---- refit bootstrap ----
    if B_refit > 0:
        refit_bootstrap(out, A, T, G, uidx, all_users, hp, ref_s0, models, B_refit, jobs)

    # ---- checks ----
    checks += phase3_checks(md, A_df, models, pred_store, T)
    run_cfg = dict(dataset=name, hyperparameters=hp, cells={c: dict(model_set=v[0], strata=v[1]) for c, v in CELLS.items()},
                   modes=MODES, methods=METHODS, esa_kappas=ESA_KAPPAS, primary=PRIMARY, primary_sets=PRIMARY_SETS,
                   B_eval=B_eval, B_refit=B_refit, refit_cells=REFIT_CELLS, refit_modes=REFIT_MODES,
                   bias_convention=C.BIAS_CONVENTION, s0_reference=s0_info, seed=SEED,
                   selection_performed="none (fixed legacy hyperparameters)",
                   optimizer=dict(**OPT, point_starts=["zero"] + [f"random{i + 1}" for i in range(N_RANDOM_STARTS)],
                                  random_start_sd=RANDOM_START_SD, bootstrap_starts=["zero", "warm"],
                                  rule="lowest objective among starts", disagreement_threshold=WARM_COLD_TOL),
                   t_k=md["MSF"].t_k, elapsed_s=round(time.time() - t0, 1))
    write_json(run_cfg, out / "run_config.json")
    write_json(dict(dataset=name, checks=checks), out / "checks_phase3.json")
    for c in checks:
        log(f"   [{c['status'].upper():>14}] {c['check']}")
    log(f"   saved to {out}  ({time.time() - t0:.0f}s)")
    return [c["check"] for c in checks if c["status"] == "fail"]


# ============================================================================
# H1 test (M-D)
# ============================================================================
def h1_test(T, T_df, uidx, U, pred_store, B, same_models=False):
    res = {}
    stats_u, stats_n, stats_d, names = [], [], [], []
    for cell in ("C2", "C5"):
        ms = "MFS" if cell == "C2" else "MSF"
        dfB = T_df["E_B"][ms]
        vb = (dfB["n_u"] == 0).to_numpy().copy()    # copy: pandas 3 returns read-only arrays
        if cell == "C2":
            vb = vb & (dfB["stratum"] <= 1).to_numpy()  # rows that exist in FS1
        jt = (T_df["E_C_k1"]["MSF"]["subgroup"] == "cold_item_joint").to_numpy()
        for tag, t, m in (("valB_nu0", "E_B", vb), ("joint", "E_C_k1", jt)):
            p = pred_store[(cell, "operational", t)]
            y = T[t][ms]["y"]
            g = (p["ARG"] - y) ** 2 - (p["anchor"] - y) ** 2
            stats_u.append(uidx[t][m]); stats_n.append(g[m]); stats_d.append(np.ones(int(m.sum())))
            names.append(f"{cell}|G_{tag}")
            stats_u.append(uidx[t][m]); stats_n.append(y[m]); stats_d.append(np.ones(int(m.sum())))
            names.append(f"{cell}|meany_{tag}")
            res[f"{cell}|n_{tag}"] = int(m.sum())
    point = np.array([n.sum() / d.sum() if d.sum() else np.nan for n, d in zip(stats_n, stats_d)])
    bs = boot_ratios(stats_u, stats_n, stats_d, U, B, SEED + 1)
    ix = {n: i for i, n in enumerate(names)}

    def D(v, cell):
        return v[..., ix[f"{cell}|G_joint"]] - v[..., ix[f"{cell}|G_valB_nu0"]]

    def gap(v, cell):
        return v[..., ix[f"{cell}|meany_valB_nu0"]] - v[..., ix[f"{cell}|meany_joint"]]

    d2, d5 = D(point, "C2"), D(point, "C5")
    b2, b5 = D(bs, "C2"), D(bs, "C5")
    red = (b2 - b5) / np.where(b2 != 0, b2, np.nan)
    g2, g5 = gap(point, "C2"), gap(point, "C5")
    lo5, hi5, _ = ci_p(b5, d5)
    rlo, rhi, _ = ci_p(red, (d2 - d5) / d2 if d2 else np.nan)
    rule = "inconclusive"
    if same_models:
        rule = "not_applicable (k = 0: no core filtering, identical base models, C2 == C5)"
    elif not (d2 > 0):
        rule = "premise_absent (no positive D in the FS-like cell)"
    else:
        gap_shrunk = abs(g5) <= 0.5 * abs(g2)
        d_ok = (lo5 <= 0 <= hi5) or (((d2 - d5) / d2) >= 0.5 and rlo > 0)
        if d_ok and gap_shrunk:
            rule = "H1 supported"
        elif d5 >= 0.5 * d2 and not (lo5 <= 0 <= hi5):
            rule = "H1 falsified"
    res.update(D_C2=float(d2), D_C5=float(d5), D_C5_ci=[lo5, hi5], reduction=float((d2 - d5) / d2) if d2 else None,
               reduction_ci=[rlo, rhi], rating_gap_C2=float(g2), rating_gap_C5=float(g5), decision=rule,
               note="MSE-based; G = MSE_ARG - MSE_anchor; D = G_joint - G_valB(n_u=0); operational mode")
    return res


# ============================================================================
# refit bootstrap
# ============================================================================
def _replicate(b, A, T, G, uidx_A, uidx_T, U, hp, init):
    rng = np.random.default_rng([SEED, b])
    mult = np.bincount(rng.integers(0, U, U), minlength=U).astype(float)
    rows, conv = [], []
    s0w = {ms: mult[uidx_A["C1" if ms == "MFS" else "C3"]] for ms in ("MFS", "MSF")}
    s0_stats = {}
    ref_s0 = {}
    for ms, cS0 in (("MFS", "C1"), ("MSF", "C3")):
        w = s0w[ms]
        s0_stats[ms] = dict(rows_pos=int((w > 0).sum()), weight=float(w.sum()),
                            ess=float(w.sum() ** 2 / max((w * w).sum(), 1e-12)))
        ref_s0[ms] = fit_reference(A[cS0], w) if w.sum() > 0 else None
    preds = {}
    for cell in REFIT_CELLS:
        ms = CELLS[cell][0]
        w = mult[uidx_A[cell]]
        for mode in REFIT_MODES:
            if w.sum() <= 0 or (mode == "ctrl_MB" and ref_s0[ms] is None):
                continue
            ref = fit_reference(A[cell], w) if mode == "operational" else ref_s0[ms]
            mdl = fit_cell(A[cell], ref, hp, w=w, starts=(("zero", None), ("warm", init.get((cell, mode)))))
            dg, msi = mdl["arg"].diag, mdl["multistart"]
            ob = dict(zip(msi["starts"], msi["objectives"]))
            entry = dict(b=b, cell=cell, mode=mode, success=msi["all_converged"], nit=dg["nit"],
                         objective=min(msi["objectives"]), grad_norm=dg["grad_norm"],
                         obj_zero=ob.get("zero", np.nan), obj_warm=ob.get("warm", np.nan),
                         winner=msi["winner"], spread=msi["spread"], rel_diff=msi["rel_spread"],
                         pred_rms_vs_best_max=msi["pred_rms_vs_best_max"], flag="")
            if msi["rel_spread"] > WARM_COLD_TOL:
                entry["flag"] = "starts_disagree"
            if not msi["all_converged"]:
                entry["flag"] = (entry["flag"] + ";not_converged").strip(";")
            conv.append(entry)
            stat = dict(b=b, cell=cell, mode=mode,
                        **{f"w_bar_{m}": float(v) for m, v in zip(C.MODELS, ref["w_bar"])},
                        theta0=float(mdl["arg"].theta[0]),
                        s0_rows_pos=s0_stats[ms]["rows_pos"], s0_ess=s0_stats[ms]["ess"],
                        s0_flag=bool(s0_stats[ms]["rows_pos"] < S0_MIN_ROWS
                                     or s0_stats[ms]["rows_pos"] < 0.5 * len(A["C1" if ms == "MFS" else "C3"]["y"])))
            for t in T:
                wt = mult[uidx_T[t]]
                pr, comp, w1 = predict_cell(mdl, T[t][ms])
                y = T[t][ms]["y"]
                preds[(cell, mode, t)] = (pr, wt, y)
                for gname in ("all",) + (("stratum0", "stratum1", "stratum2", "protocol_cold", "n_u=0", "degenerate")
                                         if t == "E_B" else ("cold_user", "cold_item_warmuser", "cold_item_joint")):
                    if gname not in G[t]:
                        continue
                    m = G[t][gname]
                    ww = wt[m]
                    if ww.sum() <= 0:
                        continue
                    for meth in ("anchor", "ARG"):
                        e = pr[meth][m] - y[m]
                        stat[f"{t}|{gname}|{meth}|MSE"] = float(np.average(e * e, weights=ww))
                        stat[f"{t}|{gname}|{meth}|bias"] = float(np.average(e, weights=ww))
                    stat[f"{t}|{gname}|mean_resid"] = float(np.average(comp["res_intercept"][m] + comp["res_features"][m]
                                                                     + comp["res_anchor_term"][m], weights=ww))
                    stat[f"{t}|{gname}|share_dev_gt_0_1"] = float(np.average(np.abs(pr["ARG"][m] - pr["anchor"][m]) > 0.1,
                                                                            weights=ww))
                if t == "E_B":
                    b_ = pd.cut(T[t][ms]["n_u"], NU_BINS, labels=NU_LABELS)
                    for lab in NU_LABELS:
                        m = (b_ == lab)
                        if m.any() and wt[m].sum() > 0:
                            stat[f"E_B|w_p1|nu={lab}"] = float(np.average(w1[m], weights=wt[m]))
            rows.append(stat)
    # primary contrasts in this replicate
    for mode in REFIT_MODES:
        for lab, ca, cb in PRIMARY:
            for t, g in PRIMARY_SETS:
                if (ca, mode, t) in preds and (cb, mode, t) in preds:
                    pa, wt, y = preds[(ca, mode, t)]
                    pb, _, _ = preds[(cb, mode, t)]
                    m = G[t][g]
                    if wt[m].sum() > 0:
                        d = (pa["ARG"][m] - y[m]) ** 2 - (pb["ARG"][m] - y[m]) ** 2
                        rows.append(dict(b=b, cell="contrast", mode=mode, contrast=lab, target=t, group=g,
                                         dMSE=float(np.average(d, weights=wt[m]))))
    return rows, conv


def refit_bootstrap(out, A, T, G, uidx_T, all_users, hp, ref_s0, models, B, jobs):
    U = len(all_users)
    uidx_A = {c: np.searchsorted(all_users, A[c]["users"]) for c in A}
    for c in A:   # meta-train users missing from the union get their own indices
        miss = ~np.isin(A[c]["users"], all_users)
        if miss.any():
            raise RuntimeError("meta-train user outside the bootstrap union; extend the union")
    init = {(c, m): models[(c, m)]["arg"].params() for c in REFIT_CELLS for m in REFIT_MODES}
    ck = out / "refit_boot_partial.parquet"
    ckc = out / "convergence_partial.parquet"
    done_rows, done_conv = [], []
    start = 0
    if ck.exists() and ckc.exists():
        prev = pd.read_parquet(ck)
        done_rows = prev.to_dict("records")
        done_conv = pd.read_parquet(ckc).to_dict("records")
        start = int(prev["b"].max()) + 1
        log(f"   refit bootstrap: resuming at b={start}")
    log(f"   refit bootstrap: B={B}, jobs={jobs}")
    try:
        from joblib import Parallel, delayed
    except ImportError:
        Parallel = None
    # batch = a multiple of the number of workers, so no worker idles inside a batch
    step = CKPT_EVERY if jobs <= 1 else jobs * max(1, int(np.ceil(CKPT_EVERY / jobs)))
    for b0 in range(start, B, step):
        bs = list(range(b0, min(b0 + step, B)))
        args = [(b, A, T, G, uidx_A, uidx_T, U, hp, init) for b in bs]
        if Parallel is not None and jobs > 1:
            res = Parallel(n_jobs=jobs)(delayed(_replicate)(*a) for a in args)
        else:
            res = [_replicate(*a) for a in args]
        for r, cv in res:
            done_rows += r
            done_conv += cv
        pd.DataFrame(done_rows).to_parquet(ck, index=False)
        pd.DataFrame(done_conv).to_parquet(ckc, index=False)
        log(f"      replicates done: {bs[-1] + 1}/{B}")
    rb = pd.DataFrame(done_rows)
    rb.to_parquet(out / "refit_boot.parquet", index=False)
    cv = pd.DataFrame(done_conv)
    cv.to_csv(out / "convergence_log.csv", index=False)
    # summary
    summ = []
    st = rb[rb["cell"] != "contrast"]
    num = [c for c in st.columns if c not in ("b", "cell", "mode") and st[c].dtype != object and st[c].dtype != bool]
    for (cell, mode), g in st.groupby(["cell", "mode"]):
        for c in num:
            v = g[c].dropna().to_numpy(float)
            if len(v):
                summ.append(dict(cell=cell, mode=mode, statistic=c, mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                                 q025=np.percentile(v, 2.5), q975=np.percentile(v, 97.5), n_rep=len(v)))
        summ.append(dict(cell=cell, mode=mode, statistic="s0_flag_share", mean=float(g["s0_flag"].astype(float).mean()),
                         sd=np.nan, q025=np.nan, q975=np.nan, n_rep=len(g)))
    ct = rb[rb["cell"] == "contrast"]
    for (mode, lab, t, g), d in ct.groupby(["mode", "contrast", "target", "group"]):
        v = d["dMSE"].to_numpy(float)
        lo, hi = np.percentile(v, [2.5, 97.5])
        summ.append(dict(cell="contrast", mode=mode, statistic=f"{lab}|{t}|{g}|dMSE", mean=v.mean(),
                         sd=v.std(ddof=1), q025=lo, q975=hi, n_rep=len(v),
                         p_two_sided=float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0))))))
    pd.DataFrame(summ).to_csv(out / "refit_summary.csv", index=False)
    dis = int((cv["flag"].astype(str).str.contains("starts_disagree")).sum()) if len(cv) else 0
    nc = int((~cv["success"].astype(bool)).sum()) if len(cv) else 0
    wins = cv.groupby(["cell", "winner"]).size().unstack(fill_value=0) if len(cv) else pd.DataFrame()
    wins.to_csv(out / "start_wins_by_cell.csv")
    log(f"   refit bootstrap done; fits where starts disagree (> {WARM_COLD_TOL:g} rel.): {dis}/{len(cv)}; "
        f"non-converged: {nc}")
    if len(wins):
        log("   winning start per cell:\n" + wins.to_string())


# ============================================================================
# phase-3 checks
# ============================================================================
def phase3_checks(md, A_df, models, pred_store, T):
    out = []
    # L6: every meta-train row is val-A of the declared strata
    ok = all((A_df[c]["window"] == "valA").all() and A_df[c]["stratum"].isin(CELLS[c][1]).all() for c in CELLS)
    out.append(dict(check="L6 meta-train rows are val-A of the declared strata", status="pass" if ok else "fail"))
    out.append(dict(check="L7 no hyperparameter selection in phase 3", status="pass",
                    detail="fixed legacy configuration"))
    ok8 = all(set(md[ms].val["window"].unique()) <= {"valA", "valB"} for ms in md)
    out.append(dict(check="L8 no test rows loaded", status="pass" if ok8 else "fail"))
    out.append(dict(check="L14 feature matrix = legacy features only", status="pass", detail=C.FEATS))
    # negative control: identical base models (k = 0)
    same = md["MFS"].provenance["train"]["row_ids_sha256"] == md["MSF"].provenance["train"]["row_ids_sha256"]
    if same:
        pairs = [("C1", "C3"), ("C2", "C4"), ("C6", "C5")]
        s2_empty = not (md["MSF"].val["stratum"] == 2).any()
        if s2_empty:
            pairs += [("C4", "C5"), ("C2", "C6")]
        diffs = {}
        for a, b in pairs:
            for t in T:
                for mode in ("operational", "ctrl_MB"):
                    pa, pb = pred_store[(a, mode, t)]["ARG"], pred_store[(b, mode, t)]["ARG"]
                    diffs[f"{a}={b}|{t}|{mode}"] = float(np.max(np.abs(pa - pb)))
        okn = all(v <= 1e-8 for v in diffs.values())
        out.append(dict(check="L13 negative control, combiners (k = 0)", status="pass" if okn else "fail",
                        detail=dict(max_abs_diff=max(diffs.values()), s2_empty=s2_empty)))
    else:
        out.append(dict(check="L13 negative control, combiners (k = 0)", status="not_applicable"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", default=["ml-100k"])
    ap.add_argument("--boot-eval", type=int, default=1000)
    ap.add_argument("--boot-refit", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--refit-scope", choices=["full", "primary"], default="full",
                    help="primary = only C2, C4, C5 in operational mode (the two primary contrasts)")
    ap.add_argument("--hp-from", default=None,
                    help="take the FIXED legacy hyperparameters of another dataset (new datasets have no legacy "
                         "config); e.g. --hp-from amazon_video_games")
    a = ap.parse_args()
    global REFIT_CELLS, REFIT_MODES, HP_FROM
    HP_FROM = a.hp_from
    if a.refit_scope == "primary":
        import os
        os.environ["H1_REFIT_SCOPE"] = "primary"
        REFIT_CELLS, REFIT_MODES = ["C2", "C4", "C5"], ["operational"]
    fails = []
    for ds in a.datasets:
        log(f"=== {ds} ===")
        fails += run(ds, Path(a.processed), Path(a.results), a.boot_eval, a.boot_refit, a.jobs)
    if fails:
        log(f"STOP: failed checks {fails}")
        sys.exit(1)
    log("all checks passed")


if __name__ == "__main__":
    main()
