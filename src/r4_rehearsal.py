"""
r4_rehearsal.py  (version v1)
================
R4: full-pipeline rehearsal with a harm-bounded gate.  Registered BEFORE any run of this script and
before the R3 result on Toys and Games was seen by its author.

Deployment s.  t0, t1, t2 = timestamp quantiles 0.70, 0.775, 0.85, all shifted by 0.075 s.
  s = 0 is the deployment of R2/R3;  s < 0 are past deployments;  s = 1, 2 lie in the locked test part.
For every s the WHOLE pipeline is rebuilt with data available at t1(s):
  5-core filter on rows with ts <= t1(s)  ->  base models on rows <= t0(s)  ->  AC combiner on ALL rows of
  (t0(s), t1(s)]  ->  predictions on (t1(s), t2(s)].
Its residuals are the error a real deployment made.  All hyperparameters are those of Video Games.

Correction for target s, from past deployments s-1 ... s-6 only (their labels are <= t1(s)):
  groups  N newcomer (no event <= t1), E established (>= 5 events <= t0), O all others
  per group and past deployment: level c0 = mean(y - AC); slope c1 = OLS slope of y - AC on standardised AC
  per coefficient: d_bar, s2 over K deployments;  s_eff^2 = max(s2, mean sampling variance, S_FLOOR^2)
    shrinkage   m = d_bar * max(0, 1 - s_eff^2 / (K d_bar^2))
    harm        under squared loss, applying m hurts iff the true coefficient b has b*sign(m) < |m|/2
    P(harm)     b ~ d_bar + s_eff sqrt(1 + 1/K) t_{K-1}   (past and next deployments exchangeable, near normal)
    gate        open iff P(harm) <= ALPHA
  R4 = clip(AC + m0 + m1 z, 1, 5), z standardised with the group's moments in deployment s-1.
Safety against degenerate or thin evidence (any one closes the gate):
  fewer than K_MIN valid past deployments;  a past deployment counts only with >= MIN_ROWS rows and
  >= MIN_USERS users in the group;  non-finite values;  sd of AC below SD_MIN (slope only).
  s_eff can never fall below the sampling error or S_FLOOR, so six equal numbers cannot open the gate alone.

Methods: AC | LAST (coefficients of s-1, no gate) | MEAN (mean, no gate) | AC3 (AC trained on its own and the
  two previous validation windows) | R4 | R4L (level only, ablation).

Stages
  dev    VG, Toys, CDs; targets s = 0, -1, -2.  Rows after t2(0) are dropped before anything else.
  lock   writes results/r4/LOCK.json with the SHA-256 of this file.
  final  needs the lock and an unchanged file; runs once per dataset.  VG, Toys, CDs: s = 1, 2;
         Movies_and_TV, Kindle_Store: s = 0, 1, 2.  12 deployments.

Go to final only if, on dev, R4 corrects something in >= 2 of the 9 targets, its mean dMSE to AC over those
targets is < 0, and its mean dMSE to LAST over the 9 targets is < 0 (all rows).
Final rules (dMSE on all rows unless stated; 95% user bootstrap)
  F0  informative: R4 corrects something in >= 4 deployments from >= 2 datasets; otherwise INCONCLUSIVE.
  F1  gain: over the corrected deployments mean dMSE(R4 - AC) < 0 and CI upper < 0 in >= 75% of them.
  F2  safety: CI upper of R4 - AC <= 0.002 in >= 11 of 12, and <= 20% of corrected groups have dMSE > 0.
  F3  needed: mean dMSE(R4 - LAST) < 0 over the 12.
  F4  quiet: where |B(AC)| <= 0.05 on N, the level correction of N is <= 0.05 in absolute value.
  Reported: everything else (N, E, O; MEAN, AC3, R4L).
No threshold changes after a result has been seen.  A changed method gets a new version number.

Usage
  python r4_rehearsal.py --selftest
  python r4_rehearsal.py --processed P --results R --datasets amazon_video_games --check
  python r4_rehearsal.py --processed P --results R --datasets amazon_video_games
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

VERSION = "v1"
ALPHA, K_MAX_PAST, K_MIN = 0.10, 6, 4
MIN_ROWS, MIN_USERS, S_FLOOR, SD_MIN = 500, 200, 0.01, 0.05
MARGIN = 0.002
S_FIRST = -6
HP_FROM = "amazon_video_games"
DEV = ["amazon_video_games", "amazon_toys_and_games", "amazon_cds_and_vinyl"]
BLIND = ["amazon_movies_and_tv", "amazon_kindle_store"]
GROUPS = ["N", "E", "O"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------- gate (pure functions)
def gate(d, var_sampling):
    """d: past coefficients; var_sampling: their squared standard errors.  Returns m and the reason."""
    d, v = np.asarray(d, float), np.asarray(var_sampling, float)
    out = dict(K=int(len(d)), mean=None, s_eff=None, shrunk=None, p_harm=None, m=0.0, open=False, why="")
    if len(d) < K_MIN:
        return dict(out, why="few past deployments")
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(v))):
        return dict(out, why="non-finite")
    K, mean = len(d), float(d.mean())
    s = float(np.sqrt(max(d.var(ddof=1), v.mean(), S_FLOOR ** 2)))
    lam = max(0.0, 1.0 - s ** 2 / (K * mean ** 2)) if mean != 0 else 0.0
    m = lam * mean
    out.update(mean=mean, s_eff=s, shrunk=m)
    if m == 0:
        return dict(out, why="shrunk to zero")
    p = float(student.cdf((abs(m) / 2 - abs(mean)) / (s * np.sqrt(1 + 1 / K)), K - 1))
    ok = p <= ALPHA
    return dict(out, p_harm=p, m=m if ok else 0.0, open=bool(ok), why="open" if ok else "harm too likely")


def coefficients(y, p, users):
    """Level and slope of the residual in one group of one past deployment, with user-clustered variances."""
    n = len(y)
    nu = len(np.unique(users)) if n else 0
    if n < MIN_ROWS or nu < MIN_USERS:
        return None
    e, mu, sd = y - p, float(p.mean()), float(p.std())
    inv = np.unique(users, return_inverse=True)[1]
    cl = lambda u: float((np.bincount(inv, weights=u) ** 2).sum() / n ** 2)  # noqa: E731
    c0 = float(e.mean())
    r = dict(n=n, users=nu, mu=mu, sd=sd, c0=c0, v0=cl(e - c0), c1=np.nan, v1=np.nan)
    if sd >= SD_MIN:
        z = (p - mu) / sd
        c1 = float((z * e).mean())
        r.update(c1=c1, v1=cl(z * (e - c0 - c1 * z)))
    return r


def decide(past):
    """past: list (most recent first) of {group: coefficients or None}."""
    dec = {}
    for g in GROUPS:
        ok = [q[g] for q in past if q[g] is not None]
        last = past[0][g] if past else None
        d = dict(moments=None if last is None else [last["mu"], last["sd"]], last=[0.0, 0.0], mean=[0.0, 0.0])
        level = gate([q["c0"] for q in ok], [q["v0"] for q in ok])
        sl = [q for q in ok if np.isfinite(q["c1"])]
        slope = gate([q["c1"] for q in sl], [q["v1"] for q in sl])
        usable = last is not None and np.isfinite(last["c1"])
        if last is None:
            level.update(m=0.0, open=False, why="group too thin in the last deployment")
        else:
            d["last"] = [last["c0"], last["c1"] if usable else 0.0]
            d["mean"] = [float(np.mean([q["c0"] for q in ok])), float(np.mean([q["c1"] for q in sl])) if usable else 0.0]
        if not usable:
            slope.update(m=0.0, open=False, why="no usable slope in the last deployment")
        d.update(level=level, slope=slope, R4=[level["m"], slope["m"]], R4L=[level["m"], 0.0])
        dec[g] = d
    return dec


def apply(p, grp, dec, which):
    q = p.astype(float).copy()
    for g in GROUPS:
        m0, m1 = dec[g][which]
        mk = grp == g
        if dec[g]["moments"] is None or (m0 == 0 and m1 == 0) or not mk.any():
            continue
        mu, sd = dec[g]["moments"]
        q[mk] = np.clip(p[mk] + m0 + (m1 * (p[mk] - mu) / sd if m1 != 0 else 0.0), 1.0, 5.0)
    return q


def selftest():
    v = [1e-6] * 6
    assert gate([-0.20, -0.22, -0.19, -0.21, -0.23, -0.20], v)["open"], "stable bias must open"
    assert not gate([-0.2, 0.2, -0.1, 0.15, -0.2, 0.1], v)["open"], "mixed signs must stay closed"
    assert not gate([0.01] * 6, v)["open"], "equal tiny values must stay closed (variance floor)"
    assert not gate([-0.2] * 6, [0.1 ** 2] * 6)["open"], "noise as large as the effect must stay closed"
    assert not gate([-0.2] * 3, v[:3])["open"], "three deployments are too few"
    assert not gate([np.nan] + [-0.2] * 5, v)["open"], "NaN must stay closed"
    rng = np.random.default_rng(0)
    log("simulated gate, K = 6, tau = 0.1 (true coefficient ~ N(mu, tau))")
    for mu in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6):
        opened = harmed = 0
        for _ in range(4000):
            x = rng.normal(mu, 0.1, 7)
            g = gate(x[:6], v)
            opened += g["open"]
            harmed += g["open"] and x[6] * np.sign(g["m"]) < abs(g["m"]) / 2
        log(f"   mu/tau {mu / 0.1:3.0f}: open {opened / 4000:.3f} | open and harmful {harmed / 4000:.3f}")
        assert harmed / 4000 <= ALPHA + 0.01
    n = 6000
    u, p = np.repeat(np.arange(n // 2), 2), rng.uniform(2, 5, n)
    grp = np.where(np.arange(n) < 3000, "N", np.where(np.arange(n) < 5700, "O", "E"))
    past = []
    for _ in range(6):
        y = p + np.where(grp == "N", -0.3 + 0.1 * (p - 3.5), 0.0) + rng.normal(0, 0.3, n)
        past.append({g: coefficients(y[grp == g], p[grp == g], u[grp == g]) for g in GROUPS})
    dec = decide(past)
    assert past[0]["E"] is None and not dec["E"]["level"]["open"], "thin group must stay closed"
    assert dec["N"]["level"]["open"] and dec["N"]["slope"]["open"] and not dec["O"]["level"]["open"]
    y = p + np.where(grp == "N", -0.3 + 0.1 * (p - 3.5), 0.0)
    a, b = np.mean((y - p) ** 2), np.mean((y - apply(p, grp, dec, "R4")) ** 2)
    assert b < 0.1 * a and np.array_equal(apply(p, grp, dec, "R4")[grp != "N"], p[grp != "N"])
    log("SELFTEST OK")


# ---------------------------------------------------------------------------- pipeline
def bounds(ts_sorted, s):
    q = lambda x: int(ts_sorted[max(int(np.ceil(round(x + 0.075 * s, 6) * len(ts_sorted))) - 1, 0)])  # noqa: E731
    return q(0.70), q(0.775), q(0.85)


def prepare(name, processed, results, s_last):
    import combiners as C
    from prepare_data import DATASETS
    pdir = processed / name
    need = [pdir / "raw" / "raw_clean.parquet", pdir / "raw" / "items.parquet",
            processed / HP_FROM / "phase2" / "MSF" / "hyperparams.json",
            results / "gating" / HP_FROM / "dev_cold" / "config.json"]
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        raise FileNotFoundError("missing: " + "; ".join(missing))
    raw = pd.read_parquet(need[0], columns=["row_id", "user", "item", "rating", "ts", "heldout"])
    ts_sorted = np.sort(raw["ts"].to_numpy(np.int64))
    B = {s: bounds(ts_sorted, s) for s in range(S_FIRST, s_last + 1)}
    raw = raw[raw["ts"] <= B[s_last][2]].reset_index(drop=True)      # later rows are never touched
    with open(need[2], encoding="utf-8") as f:
        base_hp = json.load(f)["hp"]
    return dict(dir=pdir / "r4" / VERSION, B=B, W=raw[raw["heldout"] == ""].reset_index(drop=True),
                raw=raw[["user", "ts"]], first=raw.groupby("user")["ts"].min(), items=pd.read_parquet(need[1]),
                base_hp=base_hp, hp=C.load_legacy_config(need[3]), k=DATASETS[name]["core"])


def parts(D, s):
    from base_phase2 import COLS
    from protocol import k_core
    t0, t1, t2 = D["B"][s]
    W = D["W"]
    past = W[W["ts"] <= t1].reset_index(drop=True)
    core = past[past["row_id"].isin(k_core(past, D["k"])["rows"])]
    train = core[core["ts"] <= t0][COLS].reset_index(drop=True)
    val = past[past["ts"] > t0][COLS].reset_index(drop=True)
    win = W[(W["ts"] > t1) & (W["ts"] <= t2)][COLS].reset_index(drop=True)
    n_pre = D["raw"][D["raw"]["ts"] <= t0].groupby("user").size()
    new = win["user"].map(D["first"]).to_numpy() > t1
    est = win["user"].map(n_pre).fillna(0).to_numpy() >= 5
    return train, val, win, np.where(new, "N", np.where(est, "E", "O"))


def deployment(D, s):
    """Whole pipeline of deployment s; cached.  Returns (validation frame, scored window)."""
    import r1_replay as R1
    from base_phase2 import BaseSet
    d = D["dir"] / f"s{s:+d}"
    if (d / "win.parquet").exists() and (d / "val.parquet").exists():
        return pd.read_parquet(d / "val.parquet"), pd.read_parquet(d / "win.parquet")
    t = time.time()
    train, val, win, grp = parts(D, s)
    assert int(train["ts"].max()) <= D["B"][s][0] and int(val["ts"].max()) <= D["B"][s][1]
    bs = BaseSet(train, D["items"], D["base_hp"])
    val, win = bs.predict(val, train)[R1.ARRAY_COLS], bs.predict(win, train)[R1.ARRAY_COLS]
    win = win.assign(grp=grp, AC=R1.predict(R1.fit(val, D["hp"]), win)[0])
    d.mkdir(parents=True, exist_ok=True)
    val.to_parquet(d / "val.parquet", index=False)
    win.to_parquet(d / "win.parquet", index=False)
    e = win["rating"] - win["AC"]
    log(f"   deployment {s:+d}: train {len(train):,} | combiner {len(val):,} | scored {len(win):,} | "
        "B(AC) " + " ".join(f"{g} {e[win['grp'] == g].mean():+.3f}" for g in GROUPS) + f" ({time.time() - t:.0f}s)")
    return val, win


def run(name, processed, results, targets, stage, check):
    import r1_replay as R1
    from manifest import write_json
    t_start = time.time()
    out = results / "r4" / VERSION / stage / name
    D = prepare(name, processed, results, max(targets))
    if check:
        for s in range(S_FIRST, max(targets) + 1):
            train, val, win, grp = parts(D, s)
            log(f"   deployment {s:+d}: train {len(train):,} | combiner {len(val):,} | scored {len(win):,} | "
                + " ".join(f"{g} {int((grp == g).sum()):,}" for g in GROUPS))
        log("   CHECK OK: nothing was fitted")
        return
    if stage == "final" and (out / "r4_decisions.json").exists():
        raise RuntimeError(f"{name}: the final evaluation has already been run")
    out.mkdir(parents=True, exist_ok=True)

    coef = {}
    for s in range(S_FIRST, max(targets) + 1):
        w = deployment(D, s)[1]
        g, y, p, u = w["grp"].to_numpy(), w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["user"].to_numpy()
        coef[s] = {q: coefficients(y[g == q], p[g == q], u[g == q]) for q in GROUPS}

    rows, diffs, decisions = [], [], {}
    for s in sorted(targets, reverse=True):
        prev = [q for q in range(s - 1, s - 1 - K_MAX_PAST, -1) if q >= S_FIRST]
        dec = decide([coef[q] for q in prev])
        val, w = deployment(D, s)
        log(f"   target {s:+d}: fitting AC3 ...")
        val3 = pd.concat([val] + [deployment(D, q)[0] for q in (s - 1, s - 2)], ignore_index=True)
        y, users, grp = w["rating"].to_numpy(float), w["user"].to_numpy(), w["grp"].to_numpy()
        p = w["AC"].to_numpy(float)
        P = {"AC": p, "AC3": R1.predict(R1.fit(val3, D["hp"]), w)[0]}
        for m in ("LAST", "MEAN", "R4", "R4L"):
            P[m] = apply(p, grp, dec, {"LAST": "last", "MEAN": "mean"}.get(m, m))
        for g in GROUPS + ["all"]:
            mk = np.ones(len(y), bool) if g == "all" else grp == g
            if not mk.any():
                continue
            sq = {m: (y[mk] - q[mk]) ** 2 for m, q in P.items()}
            for m, q in P.items():
                rows.append(dict(target=s, group=g, method=m, n=int(mk.sum()), MSE=float(sq[m].mean()),
                                 B=float((y[mk] - q[mk]).mean())))
            for a, b in [("R4", "AC"), ("R4", "LAST"), ("R4", "MEAN"), ("R4", "AC3"), ("R4", "R4L"),
                         ("LAST", "AC"), ("MEAN", "AC"), ("AC3", "AC")]:
                est, lo, hi = R1.user_boot_diff(users[mk], sq[a], sq[b], R1.SEED)
                diffs.append(dict(target=s, group=g, diff=f"{a} - {b}", n=int(mk.sum()), est=est, lo=lo, hi=hi))
        decisions[s] = dict(past=prev, groups=dec, corrects=[g for g in GROUPS if any(dec[g]["R4"])])
        for g in GROUPS:
            for c in ("level", "slope"):
                q = dec[g][c]
                f = lambda x: "   -  " if x is None else f"{x:+.3f}"  # noqa: E731
                log(f"   target {s:+d} {g} {c}: K {q['K']} | mean {f(q['mean'])} s {f(q['s_eff'])} "
                    f"P(harm) {f(q['p_harm'])} | m {q['m']:+.3f} | {q['why']}")
    rows, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    rows.to_csv(out / "r4_methods.csv", index=False)
    diffs.to_csv(out / "r4_diffs.csv", index=False)
    write_json(dict(dataset=name, stage=stage, version=VERSION, sha256=sha(), decisions={str(a): b for a, b in decisions.items()},
                    coefficients={str(a): b for a, b in coef.items()}, base_hp=D["base_hp"],
                    elapsed_s=round(time.time() - t_start, 1)), out / "r4_decisions.json")
    print(rows.pivot_table(index=["target", "group"], columns="method", values="MSE").round(4).to_string())
    print(rows.pivot_table(index=["target", "group"], columns="method", values="B").round(3).to_string())
    print(diffs[diffs["group"].isin(["all", "N"])].round(4).to_string(index=False))
    log(f"   saved to {out} ({time.time() - t_start:.0f}s)")


def sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", default=[])
    ap.add_argument("--stage", choices=["dev", "final"], default="dev")
    ap.add_argument("--check", action="store_true", help="count rows, fit nothing (dev only)")
    ap.add_argument("--selftest", action="store_true", help="test the gate on made-up numbers; reads no data")
    ap.add_argument("--lock", action="store_true", help="freeze this file before the final stage")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    results, lock = Path(a.results), Path(a.results) / "r4" / "LOCK.json"
    if a.lock:
        if lock.exists():
            raise RuntimeError(f"already locked: {lock}")
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps(dict(version=VERSION, sha256=sha(), time=time.strftime("%Y-%m-%d %H:%M:%S"))), encoding="utf-8")
        return log(f"locked: {lock}")
    if not a.datasets:
        ap.error("--datasets is required")
    bad = [d for d in a.datasets if d not in (DEV if a.stage == "dev" else DEV + BLIND)]
    if bad:
        raise RuntimeError(f"not allowed in stage {a.stage}: {bad}")
    if a.stage == "final":
        if a.check:
            raise RuntimeError("--check is for the dev stage")
        if not lock.exists() or json.loads(lock.read_text(encoding="utf-8"))["sha256"] != sha():
            raise RuntimeError("final needs --lock first, and the file must not change after it")
    for ds in a.datasets:
        log(f"=== {ds} ({a.stage}) ===")
        targets = [0, -1, -2] if a.stage == "dev" else ([1, 2] if ds in DEV else [0, 1, 2])
        run(ds, Path(a.processed), results, targets, a.stage, a.check)


if __name__ == "__main__":
    sys.exit(main())
