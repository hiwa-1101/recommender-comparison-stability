"""
r5_contrast.py  (R5, the last version of the method; registered before any run of this script)
==============
Deployments, groups (N newcomer, E established, O others), hyperparameters and caches are those of
r4_rehearsal.py, which is imported unchanged.  AC is fitted with r4_gpu.py's GPU loss.

Decomposition for target s.  pi = group shares in deployment s-1 (counts only, no labels of s).
  Past deployment j has level errors b_j = (N, E, O) of AC.
  S_j = sum_g pi_g b_jg   common shock            k_jg = b_jg - S_j   contrast, sum_g pi_g k_jg = 0
Proposition.  For a correction d with sum_g pi_g d_g = 0 the change of MSE over all rows is
  sum_g pi_g (d_g^2 - 2 d_g k_g): it does not depend on S.  Exact when pi holds in deployment s; else a term
  -2 S sum_g pi_g d_g remains (reported).  It holds for all rows together, not for one group alone.

One law, two orthogonal components, the same gate (P(harm) <= 0.10; floors of R4):
  common    R4.gate on S_j
  contrast  <a,b> = sum_g pi_g a_g b_g;  d_bar = mean_j k_j;
            V = max(sum_j |k_j - d_bar|^2 / (K-1), mean sampling trace, S_FLOOR^2);  d = d_bar max(0, 1 - V / (K |d_bar|^2))
            along d the correction hurts iff <k, u> < |d| / 2, u = d / |d|
            x_j = <k_j, u_(-j)>, u_(-j) = direction of the mean without j (no deployment picks its own direction)
            P(harm) = P(mean(x) + s sqrt(1 + 1/K) t_(K-1) < |d| / 2)
  R5 = clip(AC + common + contrast_g, 1, 5).   Abstention = both closed.  No slope.
A past deployment counts only if all three groups have >= MIN_ROWS rows and >= MIN_USERS users.

Methods: AC | AC+P (R3's prior on AC, rebuilt at every target; main competitor) | LAST, MEAN (levels, no gate) |
  AC3 | R5 | R5C (contrast only, ablation)

Known before registration: all R3 and R4 results on VG, Toys and CDs, hence roughly what the contrast part
does there.  Unknown: AC+P at targets -1 and -2.
Entry condition for the final stage (9 dev targets, all rows, point estimates):
  D1 R5 corrects in >= 2 targets and mean(R5 - AC) over those targets < 0
  D2 mean(R5 - LAST) over the 9 targets < 0
  D3 mean(R5 - AC+P) over the 9 targets < 0
Final rules (12 deployments: VG, Toys, CDs s = 1, 2; Movies_and_TV, Kindle_Store s = 0, 1, 2; once)
  F0 informative: corrects in >= 4 deployments from >= 2 datasets, else INCONCLUSIVE
  F1 gain: over corrected deployments mean(R5 - AC) < 0 and CI upper < 0 in >= 75% of them
  F2 safety: CI upper of R5 - AC <= 0.002 in >= 11 of 12
  F3 needed: mean(R5 - LAST) < 0 and mean(R5 - AC+P) < 0 over the 12
  F4 decomposition: sd(N - O) < sd(S) over the deployments of Movies_and_TV and of Kindle_Store, each
No threshold, group or formula changes after a result.  There is no R6.

Usage
  python r5_contrast.py --selftest
  python r5_contrast.py --processed P --results R --datasets amazon_video_games amazon_toys_and_games amazon_cds_and_vinyl
  python r5_contrast.py --results R --verdict
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

import r4_rehearsal as R4

G = R4.GROUPS
GAMMA_P = 0.5                       # AC+P only: R3's recency weight
log = R4.log


# ---------------------------------------------------------------------------- the law (pure functions)
def law(b, v, pi):
    """b, v: K x 3 level errors and squared standard errors (N, E, O); pi: shares.  Returns the decision."""
    b, v, pi = np.asarray(b, float).reshape(-1, 3), np.asarray(v, float).reshape(-1, 3), np.asarray(pi, float)
    K = len(b)
    if len(v) != K or pi.shape != (3,) or not np.isfinite(pi).all() or abs(pi.sum() - 1) > 1e-6:
        raise ValueError("law: b, v and pi do not match, or the shares do not sum to one")
    S = b @ pi
    common = R4.gate(S, v @ pi ** 2)
    c = dict(K=K, mean=None, norm=None, shrunk=None, s_eff=None, p_harm=None, d=[0.0] * 3, open=False, why="")
    if K < max(R4.K_MIN, 2):                 # also covers K = 0 and K = 1, before any division by K or K - 1
        return dict(common=common, contrast=dict(c, why="few past deployments"))
    if not (np.isfinite(b).all() and np.isfinite(v).all()):
        return dict(common=common, contrast=dict(c, why="non-finite"))
    dot = lambda x, y: float(np.sum(pi * x * y))  # noqa: E731
    k = b - S[:, None]
    m = k.mean(axis=0)
    n2 = dot(m, m)
    V = max(sum(dot(q - m, q - m) for q in k) / (K - 1), float((v @ pi).mean()), R4.S_FLOOR ** 2)
    lam = max(0.0, 1.0 - V / (K * n2)) if n2 > 0 else 0.0
    size = lam * np.sqrt(n2)
    c.update(mean=m.tolist(), norm=float(np.sqrt(n2)), shrunk=float(size))
    if size == 0:
        return dict(common=common, contrast=dict(c, why="shrunk to zero"))
    x, sv = np.empty(K), np.empty(K)
    for j in range(K):
        q = np.delete(k, j, axis=0).mean(axis=0)
        nq = np.sqrt(dot(q, q))
        if nq == 0:
            return dict(common=common, contrast=dict(c, why="no direction"))
        u = q / nq
        x[j], sv[j] = dot(k[j], u), float(np.sum((pi * u) ** 2 * v[j]))
    s = float(np.sqrt(max(x.var(ddof=1), sv.mean(), R4.S_FLOOR ** 2)))
    p = float(student.cdf((size / 2 - x.mean()) / (s * np.sqrt(1 + 1 / K)), K - 1))
    ok = p <= R4.ALPHA
    c.update(s_eff=s, p_harm=p, open=bool(ok), why="open" if ok else "harm too likely", d=(lam * m if ok else 0 * m).tolist())
    return dict(common=common, contrast=c)


def shift(p, grp, add):
    """Adds add[g] to the rows of group g; rows of untouched groups are returned as they are."""
    q = p.astype(float).copy()
    for g, a in zip(G, add):
        if a != 0:
            mk = grp == g
            q[mk] = np.clip(p[mk] + a, 1.0, 5.0)
    return q


def selftest():
    rng, pi, v = np.random.default_rng(0), np.array([0.60, 0.08, 0.32]), np.full((6, 3), 1e-6)
    k = np.array([-0.04, 0.03, 0.0])
    k[2] = -(pi[0] * k[0] + pi[1] * k[1]) / pi[2]
    shock = np.array([0.10, -0.12, 0.05, -0.08, 0.11, -0.02])
    r = law(shock[:, None] + k + rng.normal(0, 0.004, (6, 3)), v, pi)
    assert r["contrast"]["open"] and not r["common"]["open"], "stable contrast under a large shock"
    assert abs(np.dot(pi, r["contrast"]["d"])) < 1e-12, "the contrast must have zero weighted sum"
    r = law(np.full((6, 3), -0.2) + rng.normal(0, 0.004, (6, 3)), v, pi)
    assert r["common"]["open"] and not r["contrast"]["open"], "stable common level only"
    r = law(rng.normal(0, 0.1, (6, 3)), v, pi)
    assert not r["common"]["open"] and not r["contrast"]["open"], "noise: abstain"
    assert not law(shock[:3, None] + k, v[:3], pi)["contrast"]["open"], "three deployments are too few"
    for n in (0, 1, R4.K_MIN - 1):
        r = law((shock[:, None] + k)[:n], v[:n], pi)
        assert not r["common"]["open"] and not r["contrast"]["open"] and r["contrast"]["K"] == n, "too few: abstain, no error"
    pu, ku = np.array([0.92, 0.03, 0.05]), np.array([-0.02, 0.10, 0.0])
    ku[2] = -(pu[0] * ku[0] + pu[1] * ku[1]) / pu[2]
    r = law((shock[:, None] + ku)[:R4.K_MIN], v[:R4.K_MIN], pu)
    assert r["contrast"]["open"] and abs(np.dot(pu, r["contrast"]["d"])) < 1e-12, "K = K_MIN with very unequal shares"
    d, per = np.array(law(shock[:, None] + k, v, pi)["contrast"]["d"]), []
    for S in (-0.3, 0.0, 0.3):
        per.append(float(np.sum(pi * ((S + k - d) ** 2 - (S + k) ** 2))))
    assert max(per) - min(per) < 1e-12 and per[0] < 0, "invariance to the common shock"
    log(f"change of level error under shocks -0.3, 0, +0.3: {per[0]:+.5f} {per[1]:+.5f} {per[2]:+.5f}")
    log("simulated law, K = 6: contrast ~ N(mu k, tau), common shock sd 0.1")
    for ratio in (0, 1, 2, 3, 4, 6):
        opened = harmed = 0
        unit = k / np.sqrt(np.sum(pi * k * k))
        for _ in range(3000):
            e = rng.normal(0, 0.02, (7, 3))
            z = ratio * 0.02 * unit + e - (e @ pi)[:, None]
            c = law((z + rng.normal(0, 0.1, (7, 1)))[:6], v, pi)["contrast"]
            opened += c["open"]
            harmed += c["open"] and float(np.sum(pi * (np.square(c["d"]) - 2 * np.array(c["d"]) * z[6]))) > 0
        log(f"   size/tau {ratio}: open {opened / 3000:.3f} | open and harmful {harmed / 3000:.3f}")
        assert harmed / 3000 <= R4.ALPHA + 0.015
    log("SELFTEST OK")


# ---------------------------------------------------------------------------- AC+P, exactly as in R3
def acp_prior(D, s, val, model):
    """c_0, c_1: AC refitted without the newcomers of (t0, t1]; c_2, c_3: AC itself.  Newcomer rows of s, s-1, s-2, s-3."""
    import r1_replay as R1
    t0 = D["B"][s][0]
    new = val["user"].map(D["first"]).to_numpy() > t0
    rep = {0: val[new]}
    for j in (1, 2, 3):
        w = R4.deployment(D, s - j)[1]
        rep[j] = w[w["grp"] == "N"]
    if set(rep[0]["row_id"]) != set(rep[1]["row_id"]):
        raise RuntimeError("AC+P: origins 0 and 1 should hold the same rows")
    less = R1.fit(val[~new].reset_index(drop=True), D["hp"])
    c = {}
    for j, m in ((0, less), (1, less), (2, model), (3, model)):
        r = rep[j].reset_index(drop=True)
        c[j] = float((r["rating"].to_numpy(float) - R1.predict(m, r)[0]).mean())
    g = np.array([GAMMA_P ** j for j in range(4)])
    return float(g @ np.array([c[j] for j in range(4)]) / g.sum()), c


# ---------------------------------------------------------------------------- run
def run(name, processed, results, targets, stage):
    import r1_replay as R1
    from manifest import write_json
    t_start = time.time()
    out = results / "r5" / stage / name
    if stage == "final" and (out / "r5_decisions.json").exists():
        raise RuntimeError(f"{name}: the final evaluation has already been run")
    D = R4.prepare(name, processed, results, max(targets))
    out.mkdir(parents=True, exist_ok=True)
    lev, share, table = {}, {}, []
    for s in range(R4.S_FIRST, max(targets) + 1):
        w = R4.deployment(D, s)[1]
        g, y, p, u = w["grp"].to_numpy(), w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["user"].to_numpy()
        lev[s] = [R4.coefficients(y[g == q], p[g == q], u[g == q]) for q in G]
        share[s] = np.array([(g == q).mean() for q in G])
        b = np.array([float((y[g == q] - p[g == q]).mean()) for q in G])
        S = float(share[s] @ b)
        table.append(dict(deployment=s, N=b[0], E=b[1], O=b[2], S=S, N_O=b[0] - b[2], N_E=b[0] - b[1], O_E=b[2] - b[1],
                          pi_N=share[s][0], pi_E=share[s][1], pi_O=share[s][2]))
    table = pd.DataFrame(table)
    log("   level errors of AC: common shock S and pairwise contrasts")
    print(table.round(3).to_string(index=False))
    log("   sd over deployments: " + " | ".join(f"{c} {table[c].std(ddof=1):.3f}" for c in ("S", "N_O", "N_E", "O_E")))

    rows, diffs, decisions = [], [], {}
    for s in sorted(targets, reverse=True):
        prev = [q for q in range(s - 1, s - 1 - R4.K_MAX_PAST, -1) if q >= R4.S_FIRST]
        ok = [q for q in prev if all(x is not None for x in lev[q])]
        last_ok = prev[0] in ok
        pi = share[prev[0]]
        L = law([[x["c0"] for x in lev[q]] for q in ok], [[x["v0"] for x in lev[q]] for q in ok], pi)
        if not last_ok:
            L["common"].update(m=0.0, open=False, why="last deployment too thin")
            L["contrast"].update(d=[0.0] * 3, open=False, why="last deployment too thin")
        m, d = L["common"]["m"], np.array(L["contrast"]["d"])
        val, w = R4.deployment(D, s)
        y, users, grp, p = w["rating"].to_numpy(float), w["user"].to_numpy(), w["grp"].to_numpy(), w["AC"].to_numpy(float)
        model = R1.fit(val, D["hp"])
        if np.abs(R1.predict(model, w)[0] - p).max() > 1e-6:
            log("   note: refitted AC differs from the cached AC by more than 1e-6")
        mp, cj = acp_prior(D, s, val, model)
        val3 = pd.concat([val] + [R4.deployment(D, q)[0] for q in (s - 1, s - 2)], ignore_index=True)
        lvl = lambda qs: [float(np.mean([lev[q][i]["c0"] for q in qs])) if qs else 0.0 for i in range(3)]  # noqa: E731
        P = {"AC": p, "AC+P": np.where(grp == "N", p + mp, p), "AC3": R1.predict(R1.fit(val3, D["hp"]), w)[0],
             "LAST": shift(p, grp, lvl(prev[:1] if last_ok else [])), "MEAN": shift(p, grp, lvl(ok)),
             "R5C": shift(p, grp, d), "R5": shift(p, grp, m + d)}
        for g in ["all"] + G:
            mk = np.ones(len(y), bool) if g == "all" else grp == g
            if not mk.any():
                continue
            sq = {a: (y[mk] - q[mk]) ** 2 for a, q in P.items()}
            for a, q in P.items():
                rows.append(dict(target=s, group=g, method=a, n=int(mk.sum()), MSE=float(sq[a].mean()), B=float((y[mk] - q[mk]).mean())))
            for a, b in [("R5", "AC"), ("R5", "AC+P"), ("R5", "LAST"), ("R5", "MEAN"), ("R5", "AC3"), ("R5", "R5C"), ("AC+P", "AC")]:
                est, lo, hi = R1.user_boot_diff(users[mk], sq[a], sq[b], R1.SEED)
                diffs.append(dict(target=s, group=g, diff=f"{a} - {b}", n=int(mk.sum()), est=est, lo=lo, hi=hi))
        leak = float(share[s] @ d)                       # zero if the shares of s-1 still held in s
        dpi = share[s] - pi
        shock = float(table.loc[table["deployment"] == s, "S"].iloc[0])      # uses the labels of s: report only
        decisions[s] = dict(past=ok, pi_used=pi.tolist(), pi_target=share[s].tolist(),
                            pi_shift=dpi.tolist(), law=L, share_leak=leak, shock_target=shock,
                            residual_shock_term=-2.0 * shock * leak, acp=dict(m0=mp, c_j=cj), corrects=bool(m != 0 or np.any(d != 0)))
        f = lambda x: "-" if x is None else f"{x:+.3f}"  # noqa: E731
        a, c = L["common"], L["contrast"]
        log(f"   target {s:+d} common:   K {a['K']} | mean {f(a['mean'])} | P(harm) {f(a['p_harm'])} | m {a['m']:+.3f} | {a['why']}")
        log(f"   target {s:+d} contrast: K {c['K']} | mean N/E/O " + (" ".join(f(z) for z in c["mean"]) if c["mean"] else "-")
            + f" | P(harm) {f(c['p_harm'])} | d N/E/O " + " ".join(f(z) for z in d) + f" | {c['why']}")
        log(f"   target {s:+d} shares:   decided with s-1 " + " ".join(f"{z:.3f}" for z in pi) + " | s minus s-1 "
            + " ".join(f"{z:+.3f}" for z in dpi) + f" | leak {leak:+.5f} | shock term left in MSE {-2.0 * shock * leak:+.6f}")
        log(f"   target {s:+d} AC+P:     m0 {mp:+.3f} | c_j " + " ".join(f"{j}:{z:+.3f}" for j, z in cj.items()))
    rows, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    table.to_csv(out / "r5_levels.csv", index=False)
    rows.to_csv(out / "r5_methods.csv", index=False)
    diffs.to_csv(out / "r5_diffs.csv", index=False)
    write_json(dict(dataset=name, stage=stage, code=code(), decisions={str(q): z for q, z in decisions.items()},
                    elapsed_s=round(time.time() - t_start, 1)), out / "r5_decisions.json")
    print(rows.pivot_table(index=["target", "group"], columns="method", values="MSE").round(4).to_string())
    print(diffs[diffs["group"].isin(["all", "N"])].round(4).to_string(index=False))
    log(f"   saved to {out} ({time.time() - t_start:.0f}s)")


def verdict(results):
    x, corr, codes = [], {}, []
    for ds in R4.DEV:
        d = results / "r5" / "dev" / ds
        if not (d / "r5_decisions.json").exists():
            raise FileNotFoundError(f"{ds} has not been run")
        q = pd.read_csv(d / "r5_diffs.csv")
        x.append(q[q["group"] == "all"].assign(dataset=ds))
        with open(d / "r5_decisions.json", encoding="utf-8") as f:
            dec = json.load(f)
        corr.update({(ds, int(s)): z["corrects"] for s, z in dec["decisions"].items()})
        codes.append(dec["code"])
    x = pd.concat(x)
    piv = x.pivot_table(index=["dataset", "target"], columns="diff", values="est")
    want = {(ds, s) for ds in R4.DEV for s in (0, -1, -2)}
    if set(piv.index) != want or set(corr) != want or piv.isna().any().any():
        raise RuntimeError(f"results and decisions do not cover the same 9 targets: {sorted(set(piv.index) ^ set(corr))}")
    if any(c != code() for c in codes):
        raise RuntimeError("a result was produced by other code than the present files: run it again")
    piv["corrects"] = [corr[i] for i in piv.index]
    print(piv.round(4).to_string())
    on = piv[piv["corrects"]]
    n, gain = len(on), float(on["R5 - AC"].mean()) if len(on) else float("nan")
    D1, D2, D3 = n >= 2 and gain < 0, piv["R5 - LAST"].mean() < 0, piv["R5 - AC+P"].mean() < 0
    log(f"D1 corrects in {n} of {len(piv)} (opening rate {n / len(piv):.2f}), mean R5 - AC there {gain:+.5f}: {D1}")
    log(f"D2 mean R5 - LAST {piv['R5 - LAST'].mean():+.5f}: {D2}")
    log(f"D3 mean R5 - AC+P {piv['R5 - AC+P'].mean():+.5f}: {D3}")
    log("ENTRY CONDITION: " + ("PASS" if D1 and D2 and D3 else "FAIL"))


def code():
    here = Path(__file__).resolve().parent
    return {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in ("r5_contrast.py", "r4_rehearsal.py", "r4_gpu.py")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", default=[])
    ap.add_argument("--stage", choices=["dev", "final"], default="dev")
    ap.add_argument("--selftest", action="store_true", help="made-up numbers only")
    ap.add_argument("--verdict", action="store_true", help="entry condition from the three dev results")
    ap.add_argument("--lock", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    results = Path(a.results)
    if a.verdict:
        return verdict(results)
    lock = results / "r5" / "LOCK.json"
    if a.lock:
        if lock.exists():
            raise RuntimeError(f"already locked: {lock}")
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps(dict(code=code(), time=time.strftime("%Y-%m-%d %H:%M:%S"))), encoding="utf-8")
        return log(f"locked: {lock}")
    if not a.datasets:
        ap.error("--datasets is required")
    bad = [d for d in a.datasets if d not in (R4.DEV if a.stage == "dev" else R4.DEV + R4.BLIND)]
    if bad:
        raise RuntimeError(f"not allowed in stage {a.stage}: {bad}")
    if a.stage == "final" and (not lock.exists() or json.loads(lock.read_text(encoding="utf-8"))["code"] != code()):
        raise RuntimeError("final needs --lock first, and the three files must not change after it")
    if not (results / "r4" / "GPU_OK.json").exists():
        raise RuntimeError("run r4_gpu.py --compare first")
    import combiners as C
    import r4_gpu
    if not r4_gpu.torch.cuda.is_available():
        raise RuntimeError("PyTorch does not see the GPU")
    C.AnchoredResidualGate.fit = r4_gpu.gpu_fit
    for ds in a.datasets:
        log(f"=== {ds} ({a.stage}) ===")
        run(ds, Path(a.processed), results, [0, -1, -2] if a.stage == "dev" else ([1, 2] if ds in R4.DEV else [0, 1, 2]), a.stage)


if __name__ == "__main__":
    sys.exit(main())
