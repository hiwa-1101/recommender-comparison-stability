"""
gating.py  -  stage 2: Anchored Residual Gate (ARG) + ablation A1-A6
=====================================================================
Base predictors: P1 (SVD), P2 (TF-IDF content), P4 (StatBias). P3 is dropped
(its errors are almost identical to P2; the val-B check is written to
complementarity_valB.txt).

Data protocol (no leakage)
  - Base-model predictions come from base_models.py (fitted on TRAIN only),
    so val-A / val-B predictions are out-of-sample.
  - warm_val is sorted chronologically (ts, user, item) and split in half:
        val-A -> fitting of every combiner (anchor, selector, FWLS, gates, ARG)
                 and of feature standardisation (never refitted elsewhere)
        val-B -> hyperparameter selection only
  - Genuine cold users / cold items are split BY ENTITY (seed 42, no overlap):
        cold-dev  -> design diagnostics, used only with --cold-dev
        cold-test -> untouched; evaluated only with --final
  - Known minor issue: base-model hyperparameters were tuned on the whole
    warm_val (val-A + val-B). It affects all combiners equally; it will be
    removed before --final by re-tuning base models on val-A only.

Methods (ablation)
  A1 Anchor(simplex)    w_bar = argmin MSE on val-A, w >= 0, sum w = 1
  A2 Gate-ConvexAnchor  w = (1-beta) w_bar + beta softmax(W'z / tau), no residual
  A3 Residual-only      anchor + theta'g(z)                     (beta = 0)
  A4 ARG                gate + theta'g(z)                       (full method)
  A5 FWLS               sum_m sum_j v_mj z_j p_m, ridge on all coefficients
  A6 FWLS-U             as A5 but the constant-feature terms (z_0 p_m) unpenalised
  references: BestSingle(valA), Equal-Avg, BinSelector, Gate-NoAnchor, P1, P2, P4

ARG objective on val-A
  L(W, theta) = mean (r - sum_m w_m p_m - theta'g)^2 + lam_W ||W[1:]||^2 + lam_t ||theta||^2
  g(z) = [z (with constant), standardised anchor prediction]
  beta = 0 and theta = 0  ->  exactly the anchor.
  For fixed W, theta*(lam_t) = (G'G/N + lam_t I)^-1 G'e/N -> 0 as lam_t -> inf
  (a limiting property only; no finite-lambda guarantee is claimed).

Pre-registered success criteria (evaluated on val-B and cold-dev only)
  C1 overall   ML-1M, VG: RMSE(A4) <= min(A2, A5, A6) + 0.0005 ; ML-100K: RMSE(A4) <= RMSE(A1) + 0.001
  C2 sparse users  (n_u < 5, val-B): A4 - A1, user-level bootstrap 95% CI entirely < 0
  C3 sparse items  (n_i < 5, val-B): A4 - A1, CI entirely < 0
  C4 cold-dev  (cold users k=1,5 ; cold items with warm users k=1,5): A4 - A1, CI entirely < 0
  C5 interpretability: Spearman(w_P1 of A4, n_u) on val-B >= 0.3 and same sign as A2

Outputs -> results/gating/<dataset>/<dev|final>/
  ablation.csv, summary.csv, by_user_bin.csv, by_item_bin.csv, gate_weights.csv,
  residual_magnitude.csv, bootstrap.csv (with Holm), criteria.csv, sensitivity_A2.csv,
  sensitivity_A4.csv, binselector.json, complementarity_valB.txt, config.json

Usage (venv active, in the code folder):
  python gating.py                 # val-A / val-B only
  python gating.py --cold-dev      # + cold-dev diagnostics
  python gating.py --final         # ONLY when the method is frozen (cold-test + warm_test)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge  # noqa: F401  (kept for reference / reproducibility)

MODELS = ["p1", "p2", "p4"]
MNAME = {"p1": "P1_SVD", "p2": "P2_TFIDF", "p4": "P4_StatBias"}
FEATS = ["log_nu", "log_ni", "c_i", "inv_sigma", "d_ui", "abs_p1_p4", "cos_ui"]

GATE_BETAS = [0.0, 0.1, 0.25, 0.5, 0.75]      # A2 grid (beta=0 -> anchor)
ARG_BETAS = [0.25, 0.5, 0.75]                 # A4 grid (beta=0 is A3)
TAUS = [0.5, 1.0, 2.0]
LAM_W = [1e-4, 1e-2]
LAM_T = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
FWLS_ALPHAS = [0.1, 1.0, 10.0, 100.0]
BIN_EDGES = [-1, 4, 19, 99, np.inf]
BIN_LABELS = ["<5", "5-19", "20-99", ">=100"]
MIN_BIN = 200
SEED = 42
BOOT_B = 1000
TIE_TOL = 0.0005


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


# ----------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------
def raw_features(df):
    P = df[MODELS].to_numpy(float)
    return np.column_stack([
        np.log1p(df["n_u"].to_numpy(float)),
        np.log1p(df["n_i"].to_numpy(float)),
        df["c_i"].to_numpy(float),
        1.0 / (1.0 + df["sigma_u"].to_numpy(float)),
        P.std(axis=1),
        np.abs(P[:, 0] - P[:, 2]),
        np.nan_to_num(df["cos_ui"].to_numpy(float)),
    ])


class FeatureScaler:
    """Fitted on val-A only; applied unchanged everywhere else."""

    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        return self

    def transform(self, X):
        return np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])


# ----------------------------------------------------------------------------
# combiners
# ----------------------------------------------------------------------------
def fit_simplex(P, y):
    k = P.shape[1]
    obj = lambda w: float(np.mean((y - P @ w) ** 2))
    jac = lambda w: -2.0 * P.T @ (y - P @ w) / len(y)
    r = minimize(obj, np.full(k, 1.0 / k), jac=jac, method="SLSQP",
                 bounds=[(0.0, 1.0)] * k,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}])
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


class AnchoredResidualGate:
    """pred = sum_m w_m(z) p_m + theta' g(z),  w(z) = (1-beta) w_bar + beta softmax(W'z/tau).

    use_gate=False  -> beta = 0 (weights fixed at w_bar)
    use_residual=False -> theta = 0 (lam_t = infinity)
    beta = 0 and use_residual=False -> exactly the anchor.
    """

    def __init__(self, w_bar, beta=0.0, tau=1.0, lam_w=1e-4, lam_t=None,
                 use_gate=True, use_residual=True):
        self.w_bar = np.asarray(w_bar, float)
        self.beta = beta if use_gate else 0.0
        self.tau, self.lam_w, self.lam_t = tau, lam_w, lam_t
        self.use_gate, self.use_residual = use_gate and beta > 0, use_residual
        self.converged = True

    def _G(self, Z, P):
        s = (P @ self.w_bar - self.a_mu) / self.a_sd
        return np.column_stack([Z, s])

    def fit(self, Z, P, y):
        base = P @ self.w_bar
        self.a_mu, self.a_sd = float(base.mean()), float(base.std() or 1.0)   # val-A statistics
        G = self._G(Z, P)
        N, d, k, q = len(y), Z.shape[1], P.shape[1], G.shape[1]
        self.W, self.theta = np.zeros((d, k)), np.zeros(q)
        if not self.use_gate:
            if self.use_residual:
                e = y - base
                self.theta = np.linalg.solve(G.T @ G / N + self.lam_t * np.eye(q), G.T @ e / N)
            return self
        beta, tau, lam_w = self.beta, self.tau, self.lam_w
        lam_t = self.lam_t if self.use_residual else 0.0
        mask = np.ones((d, k))
        mask[0] = 0.0

        def f(x):
            W = x[: d * k].reshape(d, k)
            th = x[d * k:] if self.use_residual else np.zeros(q)
            s = softmax(Z @ W / tau)
            ps = (s * P).sum(axis=1)
            pred = (1 - beta) * base + beta * ps + G @ th
            r = y - pred
            loss = np.mean(r * r) + lam_w * np.sum((W * mask) ** 2) + lam_t * np.sum(th * th)
            g = -2.0 * r / N
            Ga = (g * beta)[:, None] * s * (P - ps[:, None])
            gW = Z.T @ Ga / tau + 2.0 * lam_w * W * mask
            if self.use_residual:
                gt = G.T @ g + 2.0 * lam_t * th
                return loss, np.concatenate([gW.ravel(), gt])
            return loss, gW.ravel()

        x0 = np.zeros(d * k + (q if self.use_residual else 0))
        res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.W = res.x[: d * k].reshape(d, k)
        if self.use_residual:
            self.theta = res.x[d * k:]
        self.converged = bool(res.success)
        return self

    def weights(self, Z):
        if not self.use_gate:
            return np.tile(self.w_bar, (len(Z), 1))
        return (1 - self.beta) * self.w_bar + self.beta * softmax(Z @ self.W / self.tau)

    def residual(self, Z, P):
        return self._G(Z, P) @ self.theta if self.use_residual else np.zeros(len(Z))

    def predict(self, Z, P):
        p = (self.weights(Z) * P).sum(axis=1) + self.residual(Z, P)
        return np.clip(p, 1.0, 5.0)


class FWLS:
    """Sill et al. (2009) style: pred = sum_m sum_j v_mj z_j p_m, ridge-regularised.
    penalize_const=False leaves the constant-feature coefficients (z_0 p_m) unpenalised."""

    def __init__(self, alpha, penalize_const=True):
        self.alpha, self.penalize_const = alpha, penalize_const

    @staticmethod
    def design(Z, P):
        return (Z[:, :, None] * P[:, None, :]).reshape(len(Z), -1)   # column j*k + m

    def fit(self, Z, P, y):
        X = self.design(Z, P)
        pen = np.full(X.shape[1], self.alpha)
        if not self.penalize_const:
            pen[: P.shape[1]] = 0.0                                    # j = 0 columns
        self.v = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
        return self

    def predict(self, Z, P):
        return np.clip(self.design(Z, P) @ self.v, 1.0, 5.0)


class BinSelector:
    def fit(self, n_u, P, y):
        b = pd.cut(n_u, BIN_EDGES, labels=False)
        groups = [[i] for i in range(len(BIN_LABELS))]
        sizes = [int((b == i).sum()) for i in range(len(BIN_LABELS))]
        merged = True
        while merged:
            merged = False
            for gi, g in enumerate(groups):
                if sum(sizes[i] for i in g) < MIN_BIN and len(groups) > 1:
                    j = gi - 1 if gi > 0 else gi + 1
                    groups[j] = sorted(groups[j] + g)
                    groups.pop(gi)
                    merged = True
                    break
        self.choice, self.report = {}, {"bin_sizes_valA": dict(zip(BIN_LABELS, sizes)), "groups": []}
        global_best = int(np.argmin([rmse(y, P[:, m]) for m in range(P.shape[1])]))
        for g in groups:
            m = np.isin(b, g)
            best = int(np.argmin([rmse(y[m], P[m, c]) for c in range(P.shape[1])])) if m.sum() else global_best
            for i in g:
                self.choice[i] = best
            self.report["groups"].append({"bins": [BIN_LABELS[i] for i in g], "n_valA": int(m.sum()),
                                          "model": MNAME[MODELS[best]]})
        return self

    def predict(self, n_u, P):
        b = pd.cut(n_u, BIN_EDGES, labels=False)
        col = np.array([self.choice[int(i)] for i in b])
        return P[np.arange(len(P)), col]


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def user_bootstrap(users, y, pa, pb, B=BOOT_B, seed=SEED):
    """RMSE(a) - RMSE(b) with users resampled; negative = a better."""
    g = pd.DataFrame({"u": users, "a": (pa - y) ** 2, "b": (pb - y) ** 2, "n": 1.0})
    agg = g.groupby("u")[["a", "b", "n"]].sum().to_numpy()
    U = len(agg)
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for b in range(B):
        c = np.bincount(rng.integers(0, U, U), minlength=U).astype(float)
        sa, sb, n = c @ agg
        diffs[b] = np.sqrt(sa / n) - np.sqrt(sb / n)
    point = rmse(y, pa) - rmse(y, pb)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return point, lo, hi, max(min(p, 1.0), 1.0 / B), U


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def entity_split(ids, seed=SEED):
    """Deterministic 50/50 split of entities: returns the set of DEV entities."""
    u = np.unique(ids)
    perm = np.random.default_rng(seed).permutation(u)
    return set(perm[: len(u) // 2].tolist())


def load_sets(pdir, cold_dev, final):
    val = pd.read_parquet(pdir / "warm_val.parquet")
    val = val.sort_values(["ts", "user", "item"], kind="mergesort").reset_index(drop=True)
    half = len(val) // 2
    sets = {"val-A": val.iloc[:half].reset_index(drop=True),
            "val-B": val.iloc[half:].reset_index(drop=True)}
    if not (cold_dev or final):
        return sets, val
    cu1 = pd.read_parquet(pdir / "cold_user_k1.parquet")
    ci1 = pd.read_parquet(pdir / "cold_item_k1.parquet")
    dev_users = entity_split(cu1["user"].to_numpy())
    dev_items = entity_split(ci1["item"].to_numpy())
    part = "dev" if cold_dev and not final else "test"
    for k in (1, 3, 5):
        cu = pd.read_parquet(pdir / f"cold_user_k{k}.parquet")
        in_dev = cu["user"].isin(dev_users).to_numpy()
        sets[f"cold_user_{part}_k{k}"] = cu[in_dev if part == "dev" else ~in_dev].reset_index(drop=True)
        ci = pd.read_parquet(pdir / f"cold_item_k{k}.parquet")
        in_dev = ci["item"].isin(dev_items).to_numpy()
        ci = ci[in_dev if part == "dev" else ~in_dev]
        flag = ci["user_in_warm_pool"].astype(bool).to_numpy()
        sets[f"cold_item_warmuser_{part}_k{k}"] = ci[flag].reset_index(drop=True)
        sets[f"joint_cold_{part}_k{k}"] = ci[~flag].reset_index(drop=True)
    if final:
        sets["warm_test"] = pd.read_parquet(pdir / "warm_test.parquet")
    return {k: v for k, v in sets.items() if len(v)}, val


# ----------------------------------------------------------------------------
# per dataset
# ----------------------------------------------------------------------------
def run_dataset(name, pdir, out, cold_dev, final):
    mode = "FINAL (cold-test + warm_test)" if final else ("dev + cold-dev" if cold_dev else "val-A / val-B only")
    log(f"=== {name} ===  [{mode}]")
    sets, val_full = load_sets(pdir, cold_dev, final)
    A, B = sets["val-A"], sets["val-B"]
    log(f"   val-A {len(A):,} | val-B {len(B):,} | other sets: "
        + ", ".join(f"{k}={len(v):,}" for k, v in sets.items() if k not in ("val-A", "val-B")))

    # P3 redundancy check on validation data (not test)
    if "p3" in B.columns:
        yb = B["rating"].to_numpy(float)
        R = pd.DataFrame({c: B[c].to_numpy(float) - yb for c in ["p1", "p2", "p3", "p4"]})
        with open(out / "complementarity_valB.txt", "w", encoding="utf-8") as f:
            f.write("Residual correlation on val-B (P1..P4):\n" + R.corr().round(4).to_string() + "\n\n")
            f.write(f"corr(p2, p3) predictions: {np.corrcoef(B['p2'], B['p3'])[0, 1]:.4f}\n")
            f.write(f"mean |p2 - p3|: {np.mean(np.abs(B['p2'] - B['p3'])):.4f}\n")

    scaler = FeatureScaler().fit(raw_features(A))
    data = {}
    for k, df in sets.items():
        data[k] = dict(Z=scaler.transform(raw_features(df)), P=df[MODELS].to_numpy(float),
                       y=df["rating"].to_numpy(float), n_u=df["n_u"].to_numpy(float),
                       n_i=df["n_i"].to_numpy(float), users=df["user"].to_numpy(), df=df)
    a, b = data["val-A"], data["val-B"]

    # ---- static references (val-A) ----
    single = {m: rmse(a["y"], a["P"][:, i]) for i, m in enumerate(MODELS)}
    best_i = MODELS.index(min(single, key=single.get))
    w_bar = fit_simplex(a["P"], a["y"])
    log("   A1 anchor w_bar: " + ", ".join(f"{MNAME[m]}={w:.3f}" for m, w in zip(MODELS, w_bar)))
    binsel = BinSelector().fit(a["n_u"], a["P"], a["y"])

    def pick(cands):
        return min(cands, key=lambda t: t[0])

    # ---- A5 / A6 FWLS ----
    a5 = pick([(rmse(b["y"], m.predict(b["Z"], b["P"])), al, m) for al in FWLS_ALPHAS
               for m in [FWLS(al, True).fit(a["Z"], a["P"], a["y"])]])
    a6 = pick([(rmse(b["y"], m.predict(b["Z"], b["P"])), al, m) for al in FWLS_ALPHAS
               for m in [FWLS(al, False).fit(a["Z"], a["P"], a["y"])]])
    log(f"   A5 FWLS alpha={a5[1]} | A6 FWLS-U alpha={a6[1]}")

    # ---- A2 gate (no residual) + no-anchor reference ----
    sens2, a2c, noan = [], [], []
    for beta in GATE_BETAS + [1.0]:
        for tau in TAUS:
            for lw in LAM_W:
                if beta == 0.0 and (tau, lw) != (TAUS[0], LAM_W[0]):
                    continue
                m = AnchoredResidualGate(w_bar, beta, tau, lw, use_gate=beta > 0, use_residual=False)
                if beta == 1.0:
                    m.beta, m.use_gate = 1.0, True
                m.fit(a["Z"], a["P"], a["y"])
                e = rmse(b["y"], m.predict(b["Z"], b["P"]))
                sens2.append(dict(beta=beta, tau=tau, lam_w=lw, valB_RMSE=round(e, 5), converged=m.converged))
                (noan if beta == 1.0 else a2c).append((e, (beta, tau, lw), m))
    a2, ga_noan = pick(a2c), pick(noan)
    log(f"   A2 chosen beta={a2[1][0]}, tau={a2[1][1]}, lam_w={a2[1][2]}")

    # ---- A3 residual only ----
    a3 = pick([(rmse(b["y"], m.predict(b["Z"], b["P"])), lt, m) for lt in LAM_T
               for m in [AnchoredResidualGate(w_bar, 0.0, lam_t=lt, use_gate=False, use_residual=True)
                         .fit(a["Z"], a["P"], a["y"])]])
    log(f"   A3 chosen lam_t={a3[1]}")

    # ---- A4 ARG ----
    sens4, a4c = [], []
    for beta in ARG_BETAS:
        for tau in TAUS:
            for lw in LAM_W:
                for lt in LAM_T:
                    m = AnchoredResidualGate(w_bar, beta, tau, lw, lt).fit(a["Z"], a["P"], a["y"])
                    e = rmse(b["y"], m.predict(b["Z"], b["P"]))
                    sens4.append(dict(beta=beta, tau=tau, lam_w=lw, lam_t=lt, valB_RMSE=round(e, 5),
                                      valA_RMSE=round(rmse(a["y"], m.predict(a["Z"], a["P"])), 5),
                                      converged=m.converged))
                    a4c.append((e, (beta, tau, lw, lt), m))
    a4 = pick(a4c)
    log(f"   A4 chosen beta={a4[1][0]}, tau={a4[1][1]}, lam_w={a4[1][2]}, lam_t={a4[1][3]}")

    g2, g3, g4 = a2[2], a3[2], a4[2]
    methods = {
        "A1 Anchor(simplex)": lambda d: d["P"] @ w_bar,
        "A2 Gate-ConvexAnchor": lambda d: g2.predict(d["Z"], d["P"]),
        "A3 Residual-only": lambda d: g3.predict(d["Z"], d["P"]),
        "A4 ARG": lambda d: g4.predict(d["Z"], d["P"]),
        "A5 FWLS": lambda d: a5[2].predict(d["Z"], d["P"]),
        "A6 FWLS-U": lambda d: a6[2].predict(d["Z"], d["P"]),
        "ref BinSelector": lambda d: binsel.predict(d["n_u"], d["P"]),
        "ref Gate-NoAnchor": lambda d: ga_noan[2].predict(d["Z"], d["P"]),
        "ref Equal-Avg": lambda d: d["P"].mean(axis=1),
        f"ref BestSingle(valA)={MNAME[MODELS[best_i]]}": lambda d: d["P"][:, best_i],
    }
    for i, m in enumerate(MODELS):
        methods[f"ref {MNAME[m]}"] = (lambda i: (lambda d: d["P"][:, i]))(i)

    rows, preds = [], {}
    for sname, d in data.items():
        for mname, fn in methods.items():
            p = fn(d)
            preds[(sname, mname)] = p
            rows.append(dict(set=sname, method=mname, n=len(d["y"]),
                             RMSE=round(rmse(d["y"], p), 4), MAE=round(mae(d["y"], p), 4)))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    abl = summ[summ["method"].str.startswith("A")]
    abl.to_csv(out / "ablation.csv", index=False, encoding="utf-8-sig")

    # ---- breakdowns ----
    def breakdown(key, fname):
        recs = []
        for sname, d in data.items():
            if sname == "val-A":
                continue
            bins = pd.cut(d[key], BIN_EDGES, labels=BIN_LABELS)
            for mname in methods:
                e2 = (d["y"] - preds[(sname, mname)]) ** 2
                for lab in BIN_LABELS:
                    m = np.asarray(bins == lab)
                    if m.sum():
                        recs.append(dict(set=sname, method=mname, bin=lab, n=int(m.sum()),
                                         RMSE=round(float(np.sqrt(e2[m].mean())), 4)))
        t = pd.DataFrame(recs)
        t.to_csv(out / fname, index=False, encoding="utf-8-sig")
        return t

    by_u = breakdown("n_u", "by_user_bin.csv")
    by_i = breakdown("n_i", "by_item_bin.csv")

    # ---- gate weights and residual magnitude ----
    wrecs, rrecs = [], []
    for sname, d in data.items():
        if sname == "val-A":
            continue
        groupings = {
            "n_u": np.asarray(pd.cut(d["n_u"], BIN_EDGES, labels=BIN_LABELS).astype(str)),
            "n_i": np.asarray(pd.cut(d["n_i"], BIN_EDGES, labels=BIN_LABELS).astype(str)),
            "disagreement": np.asarray(pd.qcut(pd.Series(d["P"].std(axis=1)).rank(method="first"), 3,
                                               labels=["low", "mid", "high"]).astype(str)),
        }
        for gname, g in (("A2 Gate-ConvexAnchor", g2), ("A4 ARG", g4)):
            W = g.weights(d["Z"])
            res = g.residual(d["Z"], d["P"])
            for gby, lab in groupings.items():
                for v in pd.unique(lab):
                    m = lab == v
                    rec = dict(set=sname, method=gname, group_by=gby, group=v, n=int(m.sum()))
                    for j, mm in enumerate(MODELS):
                        rec[f"w_{MNAME[mm]}_mean"] = round(float(W[m, j].mean()), 4)
                        rec[f"w_{MNAME[mm]}_std"] = round(float(W[m, j].std()), 4)
                    wrecs.append(rec)
                    if gname == "A4 ARG":
                        rrecs.append(dict(set=sname, group_by=gby, group=v, n=int(m.sum()),
                                          mean_residual=round(float(res[m].mean()), 4),
                                          mean_abs_residual=round(float(np.abs(res[m]).mean()), 4)))
    pd.DataFrame(wrecs).to_csv(out / "gate_weights.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rrecs).to_csv(out / "residual_magnitude.csv", index=False, encoding="utf-8-sig")

    # ---- user-level bootstrap with Holm (val-B and cold-dev only) ----
    scopes = [("val-B", "all", None), ("val-B", "n_u<5", ("n_u", 5)), ("val-B", "n_i<5", ("n_i", 5))]
    for sname in data:
        if sname.startswith(("cold_user_dev_k1", "cold_user_dev_k5",
                             "cold_item_warmuser_dev_k1", "cold_item_warmuser_dev_k5")):
            scopes.append((sname, "all", None))
    if final:
        for sname in data:
            if sname == "warm_test" or "_test_" in sname:
                scopes.append((sname, "all", None))
    others = ["A1 Anchor(simplex)", "A2 Gate-ConvexAnchor", "A3 Residual-only", "A5 FWLS", "A6 FWLS-U"]
    brecs = []
    for sname, scope, cond in scopes:
        d = data[sname]
        m = np.ones(len(d["y"]), bool) if cond is None else d[cond[0]] < cond[1]
        if m.sum() < 30:
            continue
        for o in others:
            pt, lo, hi, p, U = user_bootstrap(d["users"][m], d["y"][m],
                                              preds[(sname, "A4 ARG")][m], preds[(sname, o)][m])
            brecs.append(dict(set=sname, scope=scope, comparison=f"A4 ARG minus {o}", n=int(m.sum()),
                              users=U, delta_RMSE=round(pt, 5), ci95_low=round(lo, 5),
                              ci95_high=round(hi, 5), p_boot=round(p, 4)))
    boot = pd.DataFrame(brecs)
    if len(boot):
        boot["p_holm"] = np.round(holm(boot["p_boot"].to_numpy()), 4)
        boot["A4_better_CI"] = boot["ci95_high"] < 0
    boot.to_csv(out / "bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---- pre-registered criteria ----
    def R(sname, mname):
        return rmse(data[sname]["y"], preds[(sname, mname)])

    crit = []
    if name == "ml-100k":
        ok = R("val-B", "A4 ARG") <= R("val-B", "A1 Anchor(simplex)") + 0.001
        crit.append(("C1 overall (control: A4 <= A1 + 0.001)", ok))
    else:
        best_other = min(R("val-B", x) for x in ["A2 Gate-ConvexAnchor", "A5 FWLS", "A6 FWLS-U"])
        crit.append(("C1 overall (A4 <= min(A2,A5,A6) + 0.0005)", R("val-B", "A4 ARG") <= best_other + TIE_TOL))

    def ci_ok(sname, scope):
        r = boot[(boot["set"] == sname) & (boot["scope"] == scope)
                 & (boot["comparison"] == "A4 ARG minus A1 Anchor(simplex)")] if len(boot) else []
        return (bool(r["A4_better_CI"].iloc[0]) if len(r) else None)

    crit.append(("C2 sparse users n_u<5 (CI < 0 vs A1)", ci_ok("val-B", "n_u<5")))
    crit.append(("C3 sparse items n_i<5 (CI < 0 vs A1)", ci_ok("val-B", "n_i<5")))
    for s in ("cold_user_dev_k1", "cold_user_dev_k5", "cold_item_warmuser_dev_k1", "cold_item_warmuser_dev_k5"):
        if s in data:
            crit.append((f"C4 {s} (CI < 0 vs A1)", ci_ok(s, "all")))
    rho4 = spearmanr(g4.weights(b["Z"])[:, 0], b["n_u"]).correlation if g4.use_gate else float("nan")
    rho2 = spearmanr(g2.weights(b["Z"])[:, 0], b["n_u"]).correlation if g2.use_gate else float("nan")
    c5 = (not np.isnan(rho4)) and rho4 >= 0.3 and (np.isnan(rho2) or np.sign(rho4) == np.sign(rho2))
    crit.append((f"C5 interpretability Spearman(w_P1,n_u): A4={rho4:.3f}, A2={rho2:.3f}", c5))
    cdf = pd.DataFrame(crit, columns=["criterion", "pass"])
    cdf.to_csv(out / "criteria.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(sens2).to_csv(out / "sensitivity_A2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sens4).to_csv(out / "sensitivity_A4.csv", index=False, encoding="utf-8-sig")
    with open(out / "binselector.json", "w", encoding="utf-8") as f:
        json.dump(binsel.report, f, indent=2)
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(dict(dataset=name, mode=mode, seed=SEED, models=MODELS, features=FEATS,
                       grids=dict(gate_betas=GATE_BETAS, arg_betas=ARG_BETAS, taus=TAUS, lam_w=LAM_W,
                                  lam_t=LAM_T, fwls_alphas=FWLS_ALPHAS),
                       w_bar=dict(zip(MODELS, map(float, w_bar))),
                       chosen=dict(A2=list(a2[1]), A3=a3[1], A4=list(a4[1]), A5=a5[1], A6=a6[1]),
                       A4_theta=list(map(float, g4.theta)),
                       residual_features=["const"] + FEATS + ["anchor_pred_std"],
                       feature_mean_valA=dict(zip(FEATS, map(float, scaler.mu))),
                       feature_sd_valA=dict(zip(FEATS, map(float, scaler.sd))),
                       tie_tolerance=TIE_TOL, bootstrap_B=BOOT_B), f, indent=2)

    # ---- console ----
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    piv = summ.pivot(index="method", columns="set", values="RMSE")
    order = list(data.keys())
    print("\nRMSE (fit on val-A, select on val-B):\n" + piv[order].loc[list(methods.keys())].to_string())
    vb = by_u[by_u["set"] == "val-B"].pivot(index="method", columns="bin", values="RMSE")
    print("\nval-B RMSE by user activity n_u:\n" + vb.loc[list(methods.keys()), [c for c in BIN_LABELS if c in vb.columns]].to_string())
    vi = by_i[by_i["set"] == "val-B"].pivot(index="method", columns="bin", values="RMSE")
    print("\nval-B RMSE by item activity n_i:\n" + vi.loc[list(methods.keys()), [c for c in BIN_LABELS if c in vi.columns]].to_string())
    wv = pd.DataFrame(wrecs)
    wv = wv[(wv["set"] == "val-B") & (wv["method"] == "A4 ARG") & (wv["group_by"] == "n_u")]
    print("\nA4 ARG mean gate weights on val-B by n_u:\n"
          + wv[["group", "n"] + [f"w_{MNAME[m]}_mean" for m in MODELS]].to_string(index=False))
    rv = pd.DataFrame(rrecs)
    rv = rv[(rv["set"] == "val-B") & (rv["group_by"] == "n_u")]
    print("\nA4 ARG residual correction on val-B by n_u:\n" + rv[["group", "n", "mean_residual", "mean_abs_residual"]].to_string(index=False))
    if len(boot):
        print("\nUser-level bootstrap (negative delta = A4 better):\n"
              + boot[["set", "scope", "comparison", "delta_RMSE", "ci95_low", "ci95_high", "p_holm"]].to_string(index=False))
    print("\nPre-registered criteria:\n" + cdf.to_string(index=False))
    log(f"   saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["ml-100k", "ml-1m", "amazon_video_games"])
    ap.add_argument("--protocol", default="split_A_o70")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results/gating")
    ap.add_argument("--cold-dev", action="store_true", help="add cold-dev diagnostics (design only)")
    ap.add_argument("--final", action="store_true", help="cold-test + warm_test. Only when frozen.")
    a = ap.parse_args()
    for name in a.datasets:
        pdir = Path(a.processed) / name / f"preds_{a.protocol}"
        if not pdir.exists():
            log(f"SKIPPED {name}: {pdir} not found")
            continue
        out = Path(a.results) / name / ("final" if a.final else ("dev_cold" if a.cold_dev else "dev"))
        out.mkdir(parents=True, exist_ok=True)
        run_dataset(name, pdir, out, a.cold_dev, a.final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
