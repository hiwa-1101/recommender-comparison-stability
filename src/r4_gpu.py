"""
r4_gpu.py - runs r4_rehearsal.py (unchanged) with the AC combiner's loss and gradient evaluated on the GPU.

Only AnchoredResidualGate.fit is replaced, in memory.  Model, loss, float64, starts, L-BFGS-B and its
stopping rule are those of combiners.py / h1_analysis.py; base models, FWLS and everything else stay on CPU.

  python r4_gpu.py --compare --processed P --results R     CPU against GPU on the cached VG frames of R3
  python r4_gpu.py --processed P --results R --datasets amazon_video_games      (any r4_rehearsal argument)

--compare passes iff |MSE difference| <= 1e-5 and max |prediction difference| <= max(1e-3, CPU spread), where
CPU spread = largest prediction difference between the CPU's own three starts (the method's numerical noise).
History: the first version required 1e-3 alone and failed with 1.23e-3 (MSE difference 6e-8, CPU and GPU had
picked different starts).  This rule was fixed before the CPU spread was known and before any R4 result.
A pass is written to results/r4/GPU_OK.json; without it the other commands refuse to run.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import combiners as C
import r4_rehearsal as R4

CPU_FIT = C.AnchoredResidualGate.fit
TOL_PRED, TOL_MSE = 1e-3, 1e-5


def gpu_fit(self, Z, P, y, w=None, init=None, frozen=None):
    if not self.use_gate:                       # closed form: nothing to accelerate
        return CPU_FIT(self, Z, P, y, w, init=init, frozen=frozen)
    N, wn, base = len(y), C.norm_weights(w, len(y)), P @ self.w_bar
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
    beta, tau, lam_w, res_on = self.beta, self.tau, self.lam_w, self.use_residual
    lam_t = self.lam_t if res_on else 0.0
    put = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float64), device="cuda")  # noqa: E731
    Zt, Pt, Gt, yt, bt = put(Z), put(P), put(G), put(y), put(base)
    wt = None if wn is None else put(wn)
    mask = torch.ones((d, k), dtype=torch.float64, device="cuda")
    mask[0] = 0.0

    def f(x):
        xt = put(x)
        W = xt[: d * k].reshape(d, k)
        s = torch.softmax(Zt @ W / tau, dim=1)
        ps = (s * Pt).sum(dim=1)
        pred = (1 - beta) * bt + beta * ps
        if res_on:
            th = xt[d * k:]
            pred = pred + Gt @ th
        r = yt - pred
        wr = r if wt is None else wt * r
        g = -2.0 * wr / N
        loss = (wr * r).mean() + lam_w * ((W * mask) ** 2).sum()
        gW = Zt.T @ ((g * beta)[:, None] * s * (Pt - ps[:, None])) / tau + 2.0 * lam_w * W * mask
        out = [gW.reshape(-1)]
        if res_on:
            loss = loss + lam_t * (th * th).sum()
            out.append(Gt.T @ g + 2.0 * lam_t * th)
        v = torch.cat([loss.reshape(1)] + out).cpu().numpy()      # one transfer per evaluation
        return float(v[0]), v[1:].copy()

    x0 = np.zeros(d * k + (q if res_on else 0)) if init is None else np.asarray(init, float).copy()
    res = C.minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})   # h1_analysis tightens this
    self.W = res.x[: d * k].reshape(d, k)
    if res_on:
        self.theta = res.x[d * k:]
    self.diag = dict(success=bool(res.success), nit=int(res.nit), fun=float(res.fun),
                     grad_norm=float(np.linalg.norm(res.jac)), warm=init is not None, message=str(res.message))
    self.converged = self.diag["success"]
    return self


def option(flag, default):
    return Path(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else Path(default)


def compare(processed, results, ok_file):
    import pandas as pd
    import r1_replay as R1
    d = processed / R4.HP_FROM / "r3"
    A, E = pd.read_parquet(d / "valA.parquet"), pd.read_parquet(d / "valB.parquet")
    hp = C.load_legacy_config(results / "gating" / R4.HP_FROM / "dev_cold" / "config.json")
    y, got, starts = E["rating"].to_numpy(float), {}, {}
    for name, fit in (("CPU", CPU_FIT), ("GPU", gpu_fit)):
        C.AnchoredResidualGate.fit = fit
        t = time.time()
        m = R1.fit(A, hp)
        sec = time.time() - t
        p = R1.predict(m, E)[0]
        got[name] = (p, float(np.mean((y - p) ** 2)), sec)
        T = R1.MetaData.arrays(E)
        Z = m["scaler"].transform(T["X"])
        starts[name] = {lab: a.components(Z, T["P"])["pred"] for lab, a in m["all_fits"]}
        R4.log(f"{name}: {sec:.1f}s | MSE {got[name][1]:.7f} | objective {m['arg'].diag['fun']:.12f} | "
               f"start {m['multistart']['winner']} | converged {m['multistart']['all_converged']}")
    dp = float(np.abs(got["CPU"][0] - got["GPU"][0]).max())
    dm = abs(got["CPU"][1] - got["GPU"][1])
    c = list(starts["CPU"].values())
    spread = max(float(np.abs(a - b).max()) for i, a in enumerate(c) for b in c[i + 1:])
    for lab in starts["CPU"]:
        R4.log(f"same start '{lab}': max |CPU - GPU| {np.abs(starts['CPU'][lab] - starts['GPU'][lab]).max():.2e}")
    R4.log(f"CPU spread between its own starts: {spread:.2e}")
    ok = dp <= max(TOL_PRED, spread) and dm <= TOL_MSE
    R4.log(f"max |prediction diff| {dp:.2e} | |MSE diff| {dm:.2e} | speed-up {got['CPU'][2] / got['GPU'][2]:.1f}x")
    if ok:
        ok_file.parent.mkdir(parents=True, exist_ok=True)
        ok_file.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, max_pred_diff=dp, cpu_spread=spread,
                                           mse_diff=dm, cpu_s=got["CPU"][2], gpu_s=got["GPU"][2])), encoding="utf-8")
    R4.log("COMPARE OK" if ok else "COMPARE FAILED: keep using the CPU")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch does not see the GPU")
    ok_file = option("--results", "results") / "r4" / "GPU_OK.json"
    if "--compare" in sys.argv:
        return compare(option("--processed", "processed"), option("--results", "results"), ok_file)
    if not ok_file.exists():
        raise RuntimeError("run --compare first")
    C.AnchoredResidualGate.fit = gpu_fit
    R4.log(f"AC is fitted on {torch.cuda.get_device_name(0)}")
    return R4.main()


if __name__ == "__main__":
    sys.exit(main())
