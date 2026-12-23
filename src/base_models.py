"""
base_models.py
==============
Four base predictors for TW-MPH v2 + prediction files for the gating stage.

  P1  Biased Matrix Factorization (ALS)    r = mu + b_u + b_i + p_u^T q_i
      - Trained with alternating least squares. The LAST step of training is a
        user step, so "fold-in" of a user from his history is EXACTLY the same
        computation as training. The same fold-in is used for genuine cold users
        and (later) pseudo-cold users. Cold items are folded in symmetrically.
  P2  Static TF-IDF content model
        r = rbar_u + (v_u . x_i) / (s_u . x_i + beta)
        v_u = sum_j (r_uj - rbar_u) x_j     s_u = sum_j x_j
      (a similarity-weighted average of the user's mean-centred ratings)
  P3  Temporally decayed content model: same as P2 with weights
        a_uj = exp(-ln2 * (t_ref_u - t_uj) / half_life),  t_ref_u = last history time
  P4  Statistical bias model with shrinkage
        b_i = sum(r - mu) / (lam_i + n_i),   b_u = sum(r - mu - b_i) / (lam_u + n_u)

Every model is fitted on the TRAIN part of the chosen protocol only.
Predictions take an explicit user history (and optional item history), so the
same code serves warm users (history = train), genuine cold users (history =
first k revealed ratings) and pseudo-cold users (truncated history).

Outputs (in processed/<dataset>/preds_<protocol>/):
  warm_val.parquet, warm_test.parquet
  cold_user_k1/k3/k5.parquet, cold_item_k1/k3/k5.parquet
    columns: user, item, rating, ts, p1, p2, p3, p4,
             n_u, n_i, sigma_u, c_i, cos_ui  (+ flags from the input files)
  base_metrics.csv, hyperparams.json, models.joblib

Usage (inside the activated venv, from the code folder):
  python base_models.py --dataset ml-100k
  python base_models.py --dataset ml-1m --protocol split_B
  python base_models.py --dataset amazon_video_games --no-tune
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

LN2 = np.log(2.0)
DAY = 86400.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _group(keys):
    """Group row indices by key. Returns (unique_keys, order, start, end)."""
    keys = np.asarray(keys)
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    uniq, start = np.unique(sk, return_index=True)
    end = np.r_[start[1:], len(sk)]
    return uniq, order, start, end


def _ridge_rows(group, feats, y, d, lam, lam_b):
    """For every group solve  min ||y - [feats, 1] @ [f; b]||^2 + lam||f||^2 + lam_b b^2."""
    uniq, order, start, end = group
    out_f = np.zeros((len(uniq), d))
    out_b = np.zeros(len(uniq))
    reg = np.diag(np.r_[np.full(d, lam), lam_b])
    for k in range(len(uniq)):
        rows = order[start[k]:end[k]]
        X = np.empty((len(rows), d + 1))
        X[:, :d] = feats[rows]
        X[:, d] = 1.0
        sol = np.linalg.solve(X.T @ X + reg, X.T @ y[rows])
        out_f[k] = sol[:d]
        out_b[k] = sol[d]
    return out_f, out_b


def _rowdot(A, ia, B, ib, chunk=200_000):
    """sum(A[ia] * B[ib], axis=1) for dense A, B without building huge arrays."""
    out = np.empty(len(ia))
    for s in range(0, len(ia), chunk):
        e = s + chunk
        out[s:e] = np.einsum("ij,ij->i", A[ia[s:e]], B[ib[s:e]])
    return out


def _sparse_rowdot(V, X, iv, ix, chunk=100_000):
    """sum(V[iv] .* X[ix], axis=1) for sparse V, X."""
    out = np.empty(len(iv))
    for s in range(0, len(iv), chunk):
        e = s + chunk
        prod = V[iv[s:e]].multiply(X[ix[s:e]])
        out[s:e] = np.asarray(prod.sum(axis=1)).ravel()
    return out


# ----------------------------------------------------------------------------
# P1  Biased MF (ALS)
# ----------------------------------------------------------------------------
class BiasedMF:
    def __init__(self, d=32, lam=10.0, lam_b=10.0, n_iter=15, seed=42):
        self.d, self.lam, self.lam_b, self.n_iter, self.seed = d, lam, lam_b, n_iter, seed

    def fit(self, train):
        self.mu = float(train["rating"].mean())
        self.rmin, self.rmax = float(train["rating"].min()), float(train["rating"].max())
        self.uidx = pd.Index(np.unique(train["user"].to_numpy()))
        self.iidx = pd.Index(np.unique(train["item"].to_numpy()))
        u = self.uidx.get_indexer(train["user"].to_numpy())
        i = self.iidx.get_indexer(train["item"].to_numpy())
        r = train["rating"].to_numpy(dtype=np.float64)
        nu, ni, d = len(self.uidx), len(self.iidx), self.d
        rng = np.random.default_rng(self.seed)
        Q = rng.normal(0.0, 0.1, (ni, d))
        bi = np.zeros(ni)
        P, bu = np.zeros((nu, d)), np.zeros(nu)
        ug, ig = _group(u), _group(i)
        for _ in range(self.n_iter):
            f, b = _ridge_rows(ug, Q[i], r - self.mu - bi[i], d, self.lam, self.lam_b)
            P[ug[0]], bu[ug[0]] = f, b
            f, b = _ridge_rows(ig, P[u], r - self.mu - bu[u], d, self.lam, self.lam_b)
            Q[ig[0]], bi[ig[0]] = f, b
        # final user step  ==  fold-in of every train user from his train history
        f, b = _ridge_rows(ug, Q[i], r - self.mu - bi[i], d, self.lam, self.lam_b)
        P[ug[0]], bu[ug[0]] = f, b
        self.P, self.Q, self.bu, self.bi = P, Q, bu, bi
        return self

    def _item_table(self, items, item_hist):
        loc = self.iidx.get_indexer(items)
        ok = loc >= 0
        F = np.zeros((len(items), self.d))
        b = np.zeros(len(items))
        F[ok], b[ok] = self.Q[loc[ok]], self.bi[loc[ok]]
        if item_hist is not None and len(item_hist):
            hu = self.uidx.get_indexer(item_hist["user"].to_numpy())
            okh = hu >= 0
            Pr = np.zeros((len(item_hist), self.d))
            bur = np.zeros(len(item_hist))
            Pr[okh], bur[okh] = self.P[hu[okh]], self.bu[hu[okh]]
            y = item_hist["rating"].to_numpy(dtype=np.float64) - self.mu - bur
            g = _group(item_hist["item"].to_numpy())
            f, bb = _ridge_rows(g, Pr, y, self.d, self.lam, self.lam_b)
            pos = pd.Index(g[0]).get_indexer(items)
            m = pos >= 0
            F[m], b[m] = f[pos[m]], bb[pos[m]]
        return F, b

    def fold_in_users(self, users, user_hist):
        """Factors for `users` (sorted unique array) computed only from user_hist."""
        F = np.zeros((len(users), self.d))
        b = np.zeros(len(users))
        h = user_hist[user_hist["user"].isin(users)]
        if len(h):
            il = self.iidx.get_indexer(h["item"].to_numpy())
            ok = il >= 0
            Qh = np.zeros((len(h), self.d))
            bih = np.zeros(len(h))
            Qh[ok], bih[ok] = self.Q[il[ok]], self.bi[il[ok]]
            y = h["rating"].to_numpy(dtype=np.float64) - self.mu - bih
            g = _group(h["user"].to_numpy())
            f, bb = _ridge_rows(g, Qh, y, self.d, self.lam, self.lam_b)
            pos = np.searchsorted(users, g[0])
            F[pos], b[pos] = f, bb
        return F, b

    def predict(self, pairs, user_hist, item_hist=None):
        pu, pi = pairs["user"].to_numpy(), pairs["item"].to_numpy()
        users, pos_u = np.unique(pu, return_inverse=True)
        items, pos_i = np.unique(pi, return_inverse=True)
        Fu, bu = self.fold_in_users(users, user_hist)
        Fi, bi = self._item_table(items, item_hist)
        pred = self.mu + bu[pos_u] + bi[pos_i] + _rowdot(Fu, pos_u, Fi, pos_i)
        return np.clip(pred, self.rmin, self.rmax)


# ----------------------------------------------------------------------------
# P4  Statistical bias model
# ----------------------------------------------------------------------------
class StatBias:
    def __init__(self, lam_i=10.0, lam_u=10.0):
        self.lam_i, self.lam_u = lam_i, lam_u

    def fit(self, train):
        self.mu = float(train["rating"].mean())
        self.rmin, self.rmax = float(train["rating"].min()), float(train["rating"].max())
        g = (train["rating"] - self.mu).groupby(train["item"])
        self.bi = g.sum() / (self.lam_i + g.size())
        return self

    def _bi_for(self, items, item_hist):
        b = self.bi.reindex(items).fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        if item_hist is not None and len(item_hist):
            g = (item_hist["rating"] - self.mu).groupby(item_hist["item"])
            cold = g.sum() / (self.lam_i + g.size())
            pos = pd.Index(cold.index).get_indexer(items)
            m = pos >= 0
            b[m] = cold.to_numpy()[pos[m]]
        return b

    def predict(self, pairs, user_hist, item_hist=None):
        pu, pi = pairs["user"].to_numpy(), pairs["item"].to_numpy()
        users, pos_u = np.unique(pu, return_inverse=True)
        items, pos_i = np.unique(pi, return_inverse=True)
        bi = self._bi_for(items, item_hist)
        bu = np.zeros(len(users))
        h = user_hist[user_hist["user"].isin(users)]
        if len(h):
            bih = self.bi.reindex(h["item"].to_numpy()).fillna(0.0).to_numpy()
            resid = h["rating"].to_numpy(dtype=np.float64) - self.mu - bih
            s = pd.Series(resid).groupby(h["user"].to_numpy())
            val = s.sum() / (self.lam_u + s.size())
            bu[np.searchsorted(users, val.index.to_numpy())] = val.to_numpy()
        pred = self.mu + bu[pos_u] + bi[pos_i]
        return np.clip(pred, self.rmin, self.rmax)


# ----------------------------------------------------------------------------
# P2 / P3  Content models
# ----------------------------------------------------------------------------
class ContentModel:
    """half_life=None -> static (P2).
    decay_mode='time': half_life in DAYS, a = exp(-ln2 * (t_ref - t) / half_life)
    decay_mode='rank': half_life in INTERACTIONS, a = exp(-ln2 * back / half_life),
                       back = 0 for the most recent history item, 1 for the previous, ...
    """

    def __init__(self, n_features=800, beta=1.0, half_life=None, decay_mode="time", k_mean=5.0):
        self.n_features, self.beta = n_features, beta
        self.half_life, self.decay_mode, self.k_mean = half_life, decay_mode, k_mean

    def fit(self, train, items, shared=None):
        """items: DataFrame[item, text] with item = 0..N-1. `shared` reuses X from another model."""
        self.mu = float(train["rating"].mean())
        self.rmin, self.rmax = float(train["rating"].min()), float(train["rating"].max())
        if shared is not None:
            self.vectorizer, self.X, self.coverage, self.xnorm = (
                shared.vectorizer, shared.X, shared.coverage, shared.xnorm)
            return self
        items = items.sort_values("item").reset_index(drop=True)
        assert (items["item"].to_numpy() == np.arange(len(items))).all(), "items must be 0..N-1"
        train_items = np.unique(train["item"].to_numpy())
        texts = items["text"].fillna("").astype(str)
        self.vectorizer = TfidfVectorizer(max_features=self.n_features, stop_words="english",
                                          sublinear_tf=True, min_df=2, dtype=np.float32)
        self.vectorizer.fit(texts.iloc[train_items])          # vocabulary from TRAIN items only
        self.X = self.vectorizer.transform(texts).tocsr()       # all items (cold items too)
        F = max(len(self.vectorizer.vocabulary_), 1)
        self.coverage = np.diff(self.X.indptr) / F              # c_i = nnz(x_i) / F
        self.xnorm = np.sqrt(np.asarray(self.X.multiply(self.X).sum(axis=1)).ravel())
        return self

    def predict(self, pairs, user_hist, item_hist=None, return_cos=False):
        pu, pi = pairs["user"].to_numpy(), pairs["item"].to_numpy()
        users, pos_u = np.unique(pu, return_inverse=True)
        U, N = len(users), self.X.shape[0]
        h = user_hist[user_hist["user"].isin(users)]
        hu = np.searchsorted(users, h["user"].to_numpy())
        r = h["rating"].to_numpy(dtype=np.float64)
        n_u = np.bincount(hu, minlength=U)
        rbar = (np.bincount(hu, weights=r, minlength=U) + self.k_mean * self.mu) / (n_u + self.k_mean)
        m = r - rbar[hu]
        t = h["ts"].to_numpy(dtype=np.float64)
        if self.half_life and self.decay_mode == "time":
            tref = pd.Series(t).groupby(hu).transform("max").to_numpy()
            a = np.exp(-LN2 * (tref - t) / (self.half_life * DAY))
        elif self.half_life and self.decay_mode == "rank":
            order = np.lexsort((t, hu))                     # by user, then time
            shu = hu[order]
            starts = np.r_[0, np.flatnonzero(np.diff(shu)) + 1] if len(shu) else np.array([], int)
            lens = np.diff(np.r_[starts, len(shu)])
            cc = np.arange(len(shu)) - np.repeat(starts, lens)  # 0 = oldest
            pos = np.empty(len(h), dtype=np.int64)
            pos[order] = cc
            back = n_u[hu] - 1 - pos                        # 0 = most recent
            a = np.exp(-LN2 * back / self.half_life)
        else:
            a = np.ones(len(h))
        hi = h["item"].to_numpy()
        Mw = sp.csr_matrix((a * m, (hu, hi)), shape=(U, N))
        Ma = sp.csr_matrix((a, (hu, hi)), shape=(U, N))
        V = (Mw @ self.X).tocsr()
        S = (Ma @ self.X).tocsr()
        num = _sparse_rowdot(V, self.X, pos_u, pi)
        den = _sparse_rowdot(S, self.X, pos_u, pi)
        pred = np.clip(rbar[pos_u] + num / (den + self.beta), self.rmin, self.rmax)
        if not return_cos:
            return pred
        vnorm = np.sqrt(np.asarray(V.multiply(V).sum(axis=1)).ravel())
        cos = num / (vnorm[pos_u] * self.xnorm[pi] + 1e-12)
        return pred, cos


# ----------------------------------------------------------------------------
# context (trust) features available at prediction time
# ----------------------------------------------------------------------------
def context_features(pairs, user_hist, train_item_counts, item_hist, coverage):
    pu, pi = pairs["user"].to_numpy(), pairs["item"].to_numpy()
    users, pos_u = np.unique(pu, return_inverse=True)
    h = user_hist[user_hist["user"].isin(users)]
    g = h.groupby("user")["rating"]
    n = g.size().reindex(users).fillna(0).to_numpy()
    sd = g.std(ddof=1).reindex(users).to_numpy()
    sd = np.where((n < 2) | np.isnan(sd), 1.0, sd)
    n_i = train_item_counts.reindex(pi).fillna(0).to_numpy(dtype=np.float64, copy=True)
    if item_hist is not None and len(item_hist):
        n_i = n_i + item_hist.groupby("item").size().reindex(pi).fillna(0).to_numpy()
    return dict(n_u=n[pos_u], n_i=n_i, sigma_u=sd[pos_u], c_i=coverage[pi])


# ----------------------------------------------------------------------------
# tuning on the validation split (history = train)
# ----------------------------------------------------------------------------
def tune(train, val, items, seed, n_features=800):
    y = val["rating"].to_numpy()
    best = {}

    log("tuning P4 ...")
    res = []
    for li, lu in [(2, 2), (5, 5), (10, 10), (25, 10), (50, 25)]:
        p = StatBias(li, lu).fit(train).predict(val, train)
        res.append((rmse(y, p), dict(lam_i=li, lam_u=lu)))
    best["p4"] = min(res, key=lambda t: t[0])
    log(f"   P4 best {best['p4']}")

    log("tuning P1 ...")
    res = []
    for d in (16, 32, 64):
        for lam in (2.0, 5.0, 10.0, 20.0):
            m = BiasedMF(d=d, lam=lam, lam_b=lam, n_iter=10, seed=seed).fit(train)
            res.append((rmse(y, m.predict(val, train)), dict(d=d, lam=lam, lam_b=lam)))
            log(f"   P1 d={d} lam={lam}: val RMSE {res[-1][0]:.4f}")
    best["p1"] = min(res, key=lambda t: t[0])
    log(f"   P1 best {best['p1']}")

    log("tuning P2 ...")
    base = ContentModel(n_features=n_features).fit(train, items)
    res = []
    for beta in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        m = ContentModel(beta=beta).fit(train, items, shared=base)
        res.append((rmse(y, m.predict(val, train)), dict(beta=beta)))
        log(f"   P2 beta={beta}: val RMSE {res[-1][0]:.4f}")
    best["p2"] = min(res, key=lambda t: t[0])
    log(f"   P2 best {best['p2']}")

    log("tuning P3 ...")
    res = []
    b2 = best["p2"][1]["beta"]
    grid = [("time", hl) for hl in (1, 7, 30, 180)] + [("rank", hl) for hl in (3, 10, 30)]
    for mode, hl in grid:
        m = ContentModel(beta=b2, half_life=hl, decay_mode=mode).fit(train, items, shared=base)
        res.append((rmse(y, m.predict(val, train)), dict(beta=b2, half_life=hl, decay_mode=mode)))
        log(f"   P3 {mode} half_life={hl}: val RMSE {res[-1][0]:.4f}")
    best["p3"] = min(res, key=lambda t: t[0])
    log(f"   P3 best {best['p3']}")
    return {k: v[1] for k, v in best.items()}


DEFAULTS = dict(
    p1=dict(d=32, lam=10.0, lam_b=10.0),
    p2=dict(beta=1.0),
    p3=dict(beta=1.0, half_life=10, decay_mode="rank"),
    p4=dict(lam_i=10.0, lam_u=10.0),
)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--protocol", default="split_A_o70",
                    help="split_A_o70 (main), split_A_o55, split_A_o40, split_B")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-features", type=int, default=800)
    a = ap.parse_args()

    d = Path(a.processed) / a.dataset
    out = d / f"preds_{a.protocol}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    warm = pd.read_parquet(d / "interactions_warm.parquet")
    cold_users = pd.read_parquet(d / "cold_users.parquet")
    cold_items = pd.read_parquet(d / "cold_items.parquet")
    items = pd.read_parquet(d / "items.parquet")
    cols = ["user", "item", "rating", "ts"]
    train = warm.loc[warm[a.protocol] == "train", cols].reset_index(drop=True)
    val = warm.loc[warm[a.protocol] == "val", cols].reset_index(drop=True)
    test = warm.loc[warm[a.protocol] == "test", cols].reset_index(drop=True)
    log(f"{a.dataset} / {a.protocol}: train {len(train):,} | val {len(val):,} | test {len(test):,}")

    hp = DEFAULTS if a.no_tune else tune(train, val, items, a.seed, a.n_features)
    log(f"hyperparameters: {hp}")

    log("fitting final models ...")
    p1 = BiasedMF(**hp["p1"], n_iter=15, seed=a.seed).fit(train)
    p2 = ContentModel(n_features=a.n_features, **hp["p2"]).fit(train, items)
    p3 = ContentModel(n_features=a.n_features, **hp["p3"]).fit(train, items, shared=p2)
    p4 = StatBias(**hp["p4"]).fit(train)
    train_item_counts = train.groupby("item").size()

    def run(pairs, user_hist, item_hist=None):
        pairs = pairs.reset_index(drop=True).copy()
        pairs["p1"] = p1.predict(pairs, user_hist, item_hist)
        pairs["p2"], pairs["cos_ui"] = p2.predict(pairs, user_hist, return_cos=True)
        pairs["p3"] = p3.predict(pairs, user_hist)
        pairs["p4"] = p4.predict(pairs, user_hist, item_hist)
        for k, v in context_features(pairs, user_hist, train_item_counts, item_hist, p2.coverage).items():
            pairs[k] = v
        return pairs

    outputs = {}
    log("predicting warm val / test ...")
    outputs["warm_val"] = run(val, train)
    outputs["warm_test"] = run(test, train)

    for k in (1, 3, 5):
        log(f"predicting cold users / cold items with k={k} ...")
        rev = cold_users[(cold_users["role"] == "reveal") & (cold_users["rank"] <= k)]
        tgt = cold_users[cold_users["role"] == "target"]
        outputs[f"cold_user_k{k}"] = run(tgt, rev[cols])
        rev_i = cold_items[(cold_items["role"] == "reveal") & (cold_items["rank"] <= k)]
        tgt_i = cold_items[cold_items["role"] == "target"]
        outputs[f"cold_item_k{k}"] = run(tgt_i, train, item_hist=rev_i[cols])

    rows = []
    for name, df in outputs.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        y = df["rating"].to_numpy()
        eq = df[["p1", "p2", "p3", "p4"]].mean(axis=1).to_numpy()
        row = dict(file=name, n=len(df))
        for m in ("p1", "p2", "p3", "p4"):
            row[f"RMSE_{m}"] = round(rmse(y, df[m]), 4)
        row["RMSE_equal"] = round(rmse(y, eq), 4)
        for m in ("p1", "p4"):
            row[f"MAE_{m}"] = round(mae(y, df[m]), 4)
        rows.append(row)
    met = pd.DataFrame(rows)
    met.to_csv(out / "base_metrics.csv", index=False)
    with open(out / "hyperparams.json", "w", encoding="utf-8") as f:
        json.dump(dict(dataset=a.dataset, protocol=a.protocol, seed=a.seed,
                       tuned=not a.no_tune, hp=hp, n_features=a.n_features), f, indent=2)
    joblib.dump(dict(p1=p1, p2=p2, p3=p3, p4=p4, hp=hp), out / "models.joblib")

    pd.set_option("display.width", 200)
    print("\n" + met.to_string(index=False))
    log(f"saved to {out}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
