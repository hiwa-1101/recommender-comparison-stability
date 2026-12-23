"""
combiners.py
============
Weighted versions of the stage-2 combiners, for phase 3 of the H1 diagnostic.

Contract
--------
* Every combiner has  fit(Z, P, y, w=None, init=None, frozen=None)  and  predict(Z, P).
  Z = scaled features with a leading constant column, P = base predictions (p1, p2, p4), y = ratings.
* Sample weights.  w=None reproduces gating.py exactly (same code path).  Otherwise the weights
  are normalised to mean 1 (w~ = w * N / sum(w)) and every data term becomes a weighted mean,
      loss = (1/N) * sum_i w~_i r_i^2 + penalties,
  while penalties are left unchanged.  The penalty-to-data ratio therefore does not depend on the
  total weight: a bootstrap replicate (multiplicities summing to about N) is regularised exactly
  like the full-sample fit, and integer weights m_i give the same fit as duplicating row i m_i times.
  FWLS keeps the legacy sum-of-squares convention:  sum_i w~_i r_i^2 + alpha ||v||^2.
* frozen=  lets an analysis fix the reference quantities (scaler moments, anchor weights, the
  anchor standardisation a_mu / a_sd) to values fitted elsewhere ("controlled" estimates).
* init=   warm start for ARG (the bootstrap starts from the full-sample solution).
* diag    every fit records convergence information.

Sign convention used in phase 3:  BIAS = mean(y_hat - y)  (positive = over-prediction).
The correction a population "needs" from the anchor is mean(y - anchor) = -BIAS(anchor).
"""

import numpy as np
from scipy.optimize import minimize

MODELS = ["p1", "p2", "p4"]
FEATS = ["log_nu", "log_ni", "c_i", "inv_sigma", "d_ui", "abs_p1_p4", "cos_ui"]
RESIDUAL_TERMS = ["const"] + FEATS + ["anchor_pred_std"]
BIAS_CONVENTION = "bias = mean(y_hat - y); positive means over-prediction"


def raw_features(df):
    """Identical to gating.raw_features."""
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


def norm_weights(w, n):
    """None -> None (legacy path).  Otherwise non-negative weights rescaled to mean 1."""
    if w is None:
        return None
    w = np.asarray(w, dtype=float)
    if w.shape != (n,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative, of length N, with positive sum")
    return w * (n / w.sum())


def _wmean(x, w, axis=0):
    return x.mean(axis=axis) if w is None else np.average(x, axis=axis, weights=w)


def softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# feature scaler
# ----------------------------------------------------------------------------
class FeatureScaler:
    def fit(self, X, w=None):
        wn = norm_weights(w, len(X))
        if wn is None:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0)
        else:
            self.mu = np.average(X, axis=0, weights=wn)
            self.sd = np.sqrt(np.average((X - self.mu) ** 2, axis=0, weights=wn))
        self.sd = np.asarray(self.sd, dtype=float).copy()
        self.sd[self.sd < 1e-8] = 1.0
        self.frozen = False
        return self

    @classmethod
    def from_state(cls, mu, sd):
        s = cls()
        s.mu, s.sd, s.frozen = np.asarray(mu, float).copy(), np.asarray(sd, float).copy(), True
        return s

    def transform(self, X):
        return np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])

    def state(self):
        return dict(mu=self.mu.tolist(), sd=self.sd.tolist(), frozen=self.frozen)


# ----------------------------------------------------------------------------
# anchor: convex (simplex) least squares
# ----------------------------------------------------------------------------
def fit_simplex(P, y, w=None, return_info=False):
    k = P.shape[1]
    wn = norm_weights(w, len(y))
    if wn is None:
        obj = lambda v: float(np.mean((y - P @ v) ** 2))
        jac = lambda v: -2.0 * P.T @ (y - P @ v) / len(y)
    else:
        obj = lambda v: float(np.mean(wn * (y - P @ v) ** 2))
        jac = lambda v: -2.0 * P.T @ (wn * (y - P @ v)) / len(y)
    r = minimize(obj, np.full(k, 1.0 / k), jac=jac, method="SLSQP",
                 bounds=[(0.0, 1.0)] * k,
                 constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1.0}])
    v = np.clip(r.x, 0, None)
    v = v / v.sum()
    if return_info:
        return v, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun))
    return v


# ----------------------------------------------------------------------------
# Anchored Residual Gate
# ----------------------------------------------------------------------------
class AnchoredResidualGate:
    """pred = sum_m w_m(z) p_m + theta' g(z),  w(z) = (1-beta) w_bar + beta softmax(W'z/tau),
    g = [Z, (P w_bar - a_mu) / a_sd].  Same model and defaults as gating.AnchoredResidualGate."""

    def __init__(self, w_bar, beta=0.0, tau=1.0, lam_w=1e-4, lam_t=None,
                 use_gate=True, use_residual=True):
        self.w_bar = np.asarray(w_bar, float)
        self.beta = beta if use_gate else 0.0
        self.tau, self.lam_w, self.lam_t = tau, lam_w, lam_t
        self.use_gate, self.use_residual = use_gate and beta > 0, use_residual
        self.diag = dict(success=True, nit=0, fun=None, grad_norm=None, warm=False)

    def _G(self, Z, P):
        s = (P @ self.w_bar - self.a_mu) / self.a_sd
        return np.column_stack([Z, s])

    def fit(self, Z, P, y, w=None, init=None, frozen=None):
        N = len(y)
        wn = norm_weights(w, N)
        base = P @ self.w_bar
        if frozen is not None and "a_mu" in frozen:
            self.a_mu, self.a_sd = float(frozen["a_mu"]), float(frozen["a_sd"])
        elif wn is None:
            self.a_mu, self.a_sd = float(base.mean()), float(base.std() or 1.0)
        else:
            self.a_mu = float(np.average(base, weights=wn))
            self.a_sd = float(np.sqrt(np.average((base - self.a_mu) ** 2, weights=wn)) or 1.0)
        G = self._G(Z, P)
        d, k, q = Z.shape[1], P.shape[1], G.shape[1]
        self.W, self.theta = np.zeros((d, k)), np.zeros(q)
        ww = np.ones(N) if wn is None else wn

        if not self.use_gate:
            if self.use_residual:
                e = y - base
                if wn is None:
                    A, bvec = G.T @ G / N, G.T @ e / N
                else:
                    A, bvec = G.T @ (G * ww[:, None]) / N, G.T @ (ww * e) / N
                self.theta = np.linalg.solve(A + self.lam_t * np.eye(q), bvec)
            self.diag = dict(success=True, nit=0, fun=None, grad_norm=0.0, warm=False)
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
            if wn is None:
                data = np.mean(r * r)
                g = -2.0 * r / N
            else:
                data = np.mean(ww * r * r)
                g = -2.0 * ww * r / N
            loss = data + lam_w * np.sum((W * mask) ** 2) + lam_t * np.sum(th * th)
            Ga = (g * beta)[:, None] * s * (P - ps[:, None])
            gW = Z.T @ Ga / tau + 2.0 * lam_w * W * mask
            if self.use_residual:
                gt = G.T @ g + 2.0 * lam_t * th
                return loss, np.concatenate([gW.ravel(), gt])
            return loss, gW.ravel()

        nx = d * k + (q if self.use_residual else 0)
        x0 = np.zeros(nx) if init is None else np.asarray(init, float).copy()
        res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.W = res.x[: d * k].reshape(d, k)
        if self.use_residual:
            self.theta = res.x[d * k:]
        self.diag = dict(success=bool(res.success), nit=int(res.nit), fun=float(res.fun),
                         grad_norm=float(np.linalg.norm(res.jac)), warm=init is not None,
                         message=str(res.message))
        self.converged = self.diag["success"]
        return self

    def params(self):
        """Flat parameter vector (warm-start input for another fit of the same configuration)."""
        x = self.W.ravel()
        return np.concatenate([x, self.theta]) if self.use_residual else x

    def weights(self, Z):
        if not self.use_gate:
            return np.tile(self.w_bar, (len(Z), 1))
        return (1 - self.beta) * self.w_bar + self.beta * softmax(Z @ self.W / self.tau)

    def residual(self, Z, P):
        return self._G(Z, P) @ self.theta if self.use_residual else np.zeros(len(Z))

    def predict(self, Z, P):
        p = (self.weights(Z) * P).sum(axis=1) + self.residual(Z, P)
        return np.clip(p, 1.0, 5.0)

    def components(self, Z, P):
        """Additive pieces of the UNCLIPPED prediction (path C analysis).
        anchor + gate + res_intercept + res_features + res_anchor_term = unclipped."""
        anchor = P @ self.w_bar
        gate = ((self.weights(Z) - self.w_bar) * P).sum(axis=1)
        if self.use_residual:
            d = Z.shape[1]
            th = self.theta
            s = (anchor - self.a_mu) / self.a_sd
            r0 = np.full(len(Z), th[0])
            rf = Z[:, 1:] @ th[1:d]
            ra = th[d] * s
        else:
            r0 = rf = ra = np.zeros(len(Z))
        unclipped = anchor + gate + r0 + rf + ra
        return dict(anchor=anchor, gate=gate, res_intercept=r0, res_features=rf,
                    res_anchor_term=ra, unclipped=unclipped, pred=np.clip(unclipped, 1.0, 5.0))

    def state(self):
        return dict(w_bar=self.w_bar.tolist(), beta=self.beta, tau=self.tau, lam_w=self.lam_w,
                    lam_t=self.lam_t, a_mu=self.a_mu, a_sd=self.a_sd,
                    theta=dict(zip(RESIDUAL_TERMS, map(float, self.theta))) if self.use_residual else None,
                    diag=self.diag)


# ----------------------------------------------------------------------------
# FWLS (Sill et al. 2009)
# ----------------------------------------------------------------------------
class FWLS:
    def __init__(self, alpha, penalize_const=True):
        self.alpha, self.penalize_const = alpha, penalize_const

    @staticmethod
    def design(Z, P):
        return (Z[:, :, None] * P[:, None, :]).reshape(len(Z), -1)

    def fit(self, Z, P, y, w=None, init=None, frozen=None):
        X = self.design(Z, P)
        pen = np.full(X.shape[1], self.alpha)
        if not self.penalize_const:
            pen[: P.shape[1]] = 0.0
        wn = norm_weights(w, len(y))
        if wn is None:
            self.v = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
        else:
            self.v = np.linalg.solve(X.T @ (X * wn[:, None]) + np.diag(pen), X.T @ (wn * y))
        self.diag = dict(success=True)
        return self

    def predict(self, Z, P):
        return np.clip(self.design(Z, P) @ self.v, 1.0, 5.0)


# ----------------------------------------------------------------------------
# ESA (fixed kappa, no selection)
# ----------------------------------------------------------------------------
def evidence(n, kappa):
    n = np.asarray(n, float)
    return np.ones_like(n) if kappa == 0 else n / (n + kappa)


def esa_predict(anchor_pred, arg_pred, n_u, n_i, kappa_u, kappa_i):
    e = evidence(n_u, kappa_u) * evidence(n_i, kappa_i)
    return anchor_pred + e * (arg_pred - anchor_pred)


# ----------------------------------------------------------------------------
# legacy configuration
# ----------------------------------------------------------------------------
def load_legacy_config(path):
    """Fixed hyperparameters from results/gating/<ds>/dev_cold/config.json (legacy boundaries)."""
    import json
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    beta, tau, lam_w, lam_t = c["chosen"]["A4"]
    return dict(A4=dict(beta=beta, tau=tau, lam_w=lam_w, lam_t=lam_t), A5_alpha=c["chosen"]["A5"],
                source=str(path),
                note=("Hyperparameters were chosen under the legacy boundaries and are held FIXED here. "
                      "They are not re-selected, so within-phase comparisons between cells are not "
                      "affected by the choice."))
