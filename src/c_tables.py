"""
c_tables.py - tables of the analytic paper (rules written before this script was run on anything).

Question: does a comparison that is significant in one deployment keep its sign in the next one?
Five datasets, three targets each: VG, Toys, CDs at s = -2, -1, 0 (R5 dev) and Movies, Google at s = 0, 1, 2 (test B).

Status: EXPLORATORY.  The reversals were noticed in the output of test B, so they are described here, not tested.
Verdicts of R3, R4, R5 and test B do not change.  Kindle_Store and the last 15% of VG, Toys and CDs stay closed.

What is read and what is computed
  test B      only read.  Nothing is fitted again.  R5 = AC in all six targets, so X - AC = -(R5 - X), exactly.
  dev         R5 saved no interval for LAST - AC, MEAN - AC, AC3 - AC or for SC.  LAST and MEAN come from the cached
              predictions; SC is fitted once per target (9 fits), AC3 only where R5 differs from AC.
              Same frozen functions and hyperparameters.  Base models are never trained; a missing cache is an error.

Fixed definitions
  comparisons   AC - SC on newcomers (N);  AC+P - AC, LAST - AC, MEAN - AC, AC3 - AC on all rows.  Negative = first is better.
  significant   the 95% user-bootstrap interval excludes 0
  reversal      two targets of one dataset are significant with opposite signs
  neighbours    targets s and s+1: 2 pairs per dataset, 10 per comparison
  not repeated  significant at s, but not significant with the same sign at s+1
  strict        the same counts when |est| must also be >= 0.1% of MSE(AC) and the interval, widened by 3.29/1.96
                (about 99.9%), must exclude 0
  between/within  sd of est over the 3 targets, pooled over datasets, divided by the pooled bootstrap standard error
                (interval width / 3.92).  About 1 if user sampling were the only source of variation.
  decomposition   MSE(AC) - MSE(SC) = [B(AC)^2 - B(SC)^2] + rest
Neighbouring targets share data (the scored window of s is the combiner window of s+1), so they are not independent.

  python c_tables.py --processed P --results R
Output: results/c/{c_long, c_reversals, c_variation, c_decomposition, c_levels}.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

import r4_rehearsal as R4
import r5_contrast as R5

DEV, BLIND = R4.DEV, ["amazon_movies_and_tv", "google_local_alabama"]
TARGETS = {**{d: [-2, -1, 0] for d in DEV}, **{d: [0, 1, 2] for d in BLIND}}
SHORT = dict(zip(DEV + BLIND, ["VG", "Toys", "CDs", "Movies", "Google"]))
MAIN = [("AC - SC", "N"), ("AC+P - AC", "all"), ("LAST - AC", "all"), ("MEAN - AC", "all"), ("AC3 - AC", "all")]
MIN_REL, WIDE = 0.001, 3.29 / 1.96
log = R4.log


# ---------------------------------------------------------------------------- dev: the missing intervals
def fill_dev(name, processed, results, out):
    import combiners as C
    import r1_replay as R1
    import r4_gpu
    from protocol import k_core
    f_diff, f_sc = out / f"dev_{name}_diffs.csv", out / f"dev_{name}_sc.csv"
    if f_diff.exists() and f_sc.exists():
        return
    if not (results / "r4" / "GPU_OK.json").exists() or not r4_gpu.torch.cuda.is_available():
        raise RuntimeError("the GPU check of r4_gpu.py is missing or PyTorch does not see the GPU")
    C.AnchoredResidualGate.fit = r4_gpu.gpu_fit
    src = results / "r5" / "dev" / name
    old, saved = pd.read_csv(src / "r5_diffs.csv"), pd.read_csv(src / "r5_methods.csv")
    D = R4.prepare(name, processed, results, 0)
    for s in range(R4.S_FIRST, 1):
        for q in ("val", "win"):
            if not (D["dir"] / f"s{s:+d}" / f"{q}.parquet").exists():
                raise FileNotFoundError(f"{name}: cached deployment {s:+d} is missing; nothing is trained here")
    lev = {}
    for s in range(R4.S_FIRST, 0):
        w = R4.deployment(D, s)[1]
        g, y, p, u = w["grp"].to_numpy(), w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["user"].to_numpy()
        lev[s] = [R4.coefficients(y[g == q], p[g == q], u[g == q]) for q in R4.GROUPS]
    diffs, scs = [], []
    for s in TARGETS[name]:
        val, w = R4.deployment(D, s)
        y, ac, g, u = w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["grp"].to_numpy(), w["user"].to_numpy()
        prev = [q for q in range(s - 1, s - 1 - R4.K_MAX_PAST, -1) if q >= R4.S_FIRST]
        ok = [q for q in prev if all(x is not None for x in lev[q])]
        level = lambda qs: [float(np.mean([lev[q][i]["c0"] for q in qs])) if qs else 0.0 for i in range(3)]  # noqa: E731
        P = {"LAST": R5.shift(ac, g, level(prev[:1] if prev[0] in ok else [])), "MEAN": R5.shift(ac, g, level(ok))}
        z = old[(old["target"] == s) & (old["diff"] == "R5 - AC")]
        if (z[["est", "lo", "hi"]].abs().to_numpy() > 0).any():
            val3 = pd.concat([val] + [R4.deployment(D, q)[0] for q in (s - 1, s - 2)], ignore_index=True)
            P["AC3"] = R1.predict(R1.fit(val3, D["hp"]), w)[0]
        past = D["W"][D["W"]["ts"] <= D["B"][s][1]].reset_index(drop=True)
        core = val[val["row_id"].isin(k_core(past, D["k"])["rows"])].reset_index(drop=True)
        sc = R1.predict(R1.fit(core, D["hp"]), w)[0]
        for q in ["all"] + R4.GROUPS:
            mk = np.ones(len(y), bool) if q == "all" else g == q
            if not mk.any():
                continue
            e2 = (y[mk] - ac[mk]) ** 2
            for m, p in P.items():
                a2 = (y[mk] - p[mk]) ** 2
                was = float(saved[(saved["target"] == s) & (saved["group"] == q) & (saved["method"] == m)].iloc[0]["MSE"])
                if abs(a2.mean() - was) > (1e-4 if m == "AC3" else 1e-8):
                    raise RuntimeError(f"{name} {s:+d} {q} {m}: MSE {a2.mean():.8f} here, {was:.8f} in the R5 output")
                est, lo, hi = R1.user_boot_diff(u[mk], a2, e2, R1.SEED)
                diffs.append(dict(target=s, group=q, diff=f"{m} - AC", n=int(mk.sum()), est=est, lo=lo, hi=hi))
            est, lo, hi = R1.user_boot_diff(u[mk], e2, (y[mk] - sc[mk]) ** 2, R1.SEED)
            scs.append(dict(target=s, group=q, n=int(mk.sum()), sc_rows=len(core), ac_rows=len(val),
                            MSE_SC=float(np.mean((y[mk] - sc[mk]) ** 2)), B_SC=float((y[mk] - sc[mk]).mean()),
                            MSE_AC=float(e2.mean()), B_AC=float((y[mk] - ac[mk]).mean()), est=est, lo=lo, hi=hi))
        log(f"   {SHORT[name]} target {s:+d}: SC on {len(core):,} of {len(val):,} rows | AC - SC on N {scs[-3]['est']:+.4f}")
    pd.DataFrame(diffs).to_csv(f_diff, index=False)
    pd.DataFrame(scs).to_csv(f_sc, index=False)


# ---------------------------------------------------------------------------- one long table
def collect(name, results, out):
    stage = "dev" if name in DEV else "blind"
    d = results / "r5" / stage / name
    df, me = pd.read_csv(d / "r5_diffs.csv"), pd.read_csv(d / "r5_methods.csv")
    sc = pd.read_csv(out / f"dev_{name}_sc.csv" if stage == "dev" else d / "b_sc.csv")
    extra = pd.read_csv(out / f"dev_{name}_diffs.csv") if stage == "dev" else None
    rows = []
    for s in TARGETS[name]:
        for g in ["all"] + R4.GROUPS:
            get = lambda q: df[(df["target"] == s) & (df["group"] == g) & (df["diff"] == q)].iloc[0]  # noqa: E731
            same = bool((get("R5 - AC")[["est", "lo", "hi"]].astype(float).abs() == 0).all())
            mse = float(me[(me["target"] == s) & (me["group"] == g) & (me["method"] == "AC")].iloc[0]["MSE"])
            add = lambda c, est, lo, hi: rows.append(dict(dataset=SHORT[name], stage=stage, target=s, group=g,  # noqa: E731
                                                          comparison=c, est=est, lo=lo, hi=hi, MSE_AC=mse))
            x = sc[(sc["target"] == s) & (sc["group"] == g)].iloc[0]
            if abs(x["MSE_AC"] - mse) > 1e-8:
                raise RuntimeError(f"{name} {s:+d} {g}: MSE(AC) differs between two files")
            add("AC - SC", x["est"], x["lo"], x["hi"])
            x = get("AC+P - AC")
            add("AC+P - AC", x["est"], x["lo"], x["hi"])
            for m in ("LAST", "MEAN", "AC3"):
                e = None if extra is None else extra[(extra["target"] == s) & (extra["group"] == g) & (extra["diff"] == f"{m} - AC")]
                if e is not None and len(e):
                    x = e.iloc[0]
                    add(f"{m} - AC", x["est"], x["lo"], x["hi"])
                elif same:
                    x = get(f"R5 - {m}")
                    add(f"{m} - AC", -x["est"], -x["hi"], -x["lo"])
                else:
                    raise RuntimeError(f"{name} {s:+d} {g}: no interval for {m} - AC")
    levels = pd.read_csv(d / "r5_levels.csv").assign(dataset=SHORT[name])
    return pd.DataFrame(rows), sc.assign(dataset=SHORT[name], stage=stage), levels


# ---------------------------------------------------------------------------- the fixed counts
def signs(x):
    x = x.copy()
    x["sig"] = np.where(x["hi"] < 0, -1, np.where(x["lo"] > 0, 1, 0))
    lo, hi = x["est"] - WIDE * (x["est"] - x["lo"]), x["est"] + WIDE * (x["hi"] - x["est"])
    big = x["est"].abs() >= MIN_REL * x["MSE_AC"]
    x["strict"] = np.where(big & (hi < 0), -1, np.where(big & (lo > 0), 1, 0))
    return x


def reversals(x, col):
    rev, near, repeat, first = [], 0, 0, 0
    for ds, q in x.groupby("dataset", sort=False):
        z = q.sort_values("target")[col].to_list()
        if 1 in z and -1 in z:
            rev.append(ds)
        for a, b in zip(z[:-1], z[1:]):
            near += a * b == -1
            first += a != 0
            repeat += a != 0 and a == b
    return dict(significant=int((x[col] != 0).sum()), better=int((x[col] == -1).sum()), worse=int((x[col] == 1).sum()),
                datasets_reversed=len(rev), which=" ".join(rev) or "-", neighbour_reversals=int(near),
                first_significant=int(first), not_repeated=int(first - repeat))


def variation(x):
    q = x.groupby("dataset", sort=False)
    between = float(np.sqrt(q["est"].var(ddof=1).mean()))
    within = float(np.sqrt((((x["hi"] - x["lo"]) / 3.92) ** 2).mean()))
    m = q["est"].mean()
    h = float(student.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)))
    return dict(mean=float(m.mean()), lo_datasets=float(m.mean()) - h, hi_datasets=float(m.mean()) + h,
                sd_between_targets=between, se_bootstrap=within, ratio=between / within)


def tables(results, out):
    got = [collect(n, results, out) for n in DEV + BLIND]
    x = signs(pd.concat([a for a, _, _ in got], ignore_index=True))
    sc, lev = pd.concat([b for _, b, _ in got], ignore_index=True), pd.concat([c for _, _, c in got], ignore_index=True)
    if len(x) != 15 * 4 * 5 or x[["est", "lo", "hi"]].isna().any().any():
        raise RuntimeError("the long table is incomplete")
    x.to_csv(out / "c_long.csv", index=False)

    log("Table 1.  est [95% interval] per target; * = interval excludes 0")
    for c, g in MAIN:
        print(f"\n{c} on {g}")
        for ds, q in x[(x["comparison"] == c) & (x["group"] == g)].groupby("dataset", sort=False):
            print(f"  {ds:7s}" + "  ".join(f"{r.target:+d}: {r.est:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]{'*' if r.sig else ' '}"
                                          for r in q.sort_values("target").itertuples()))

    rev, var = [], []
    for g in ("all", "N"):
        for c, main_g in MAIN:
            q = x[(x["comparison"] == c) & (x["group"] == g)]
            for col in ("sig", "strict"):
                rev.append(dict(comparison=c, group=g, main=g == main_g, rule=col, **reversals(q, col)))
            var.append(dict(comparison=c, group=g, main=g == main_g, **variation(q)))
    rev, var = pd.DataFrame(rev), pd.DataFrame(var)
    rev.to_csv(out / "c_reversals.csv", index=False)
    var.to_csv(out / "c_variation.csv", index=False)
    print()
    log("Table 2.  reversals (15 targets, 5 datasets, 10 neighbour pairs per row)")
    print(rev.sort_values(["main", "rule"], ascending=[False, True], kind="stable").to_string(index=False))
    m = rev[rev["main"]].groupby("rule", sort=False)[["datasets_reversed", "neighbour_reversals", "first_significant", "not_repeated"]].sum()
    log("main comparisons together (of 25 dataset-comparison cells and 50 neighbour pairs)")
    print(m.to_string())
    print()
    log("Table 3.  variation between targets against the bootstrap error; mean and interval over the 5 datasets (t, 4 df)")
    print(var.sort_values("main", ascending=False, kind="stable").round(5).to_string(index=False))

    sc["total"] = sc["MSE_AC"] - sc["MSE_SC"]
    sc["level_part"] = sc["B_AC"] ** 2 - sc["B_SC"] ** 2
    sc["rest"] = sc["total"] - sc["level_part"]
    dec = sc[["dataset", "stage", "target", "group", "n", "B_SC", "B_AC", "total", "level_part", "rest"]]
    dec.to_csv(out / "c_decomposition.csv", index=False)
    print()
    log("Table 4.  MSE(AC) - MSE(SC) on newcomers = level part + rest")
    q = dec[dec["group"] == "N"].sort_values(["stage", "dataset", "target"])
    print(q.drop(columns="group").round(4).to_string(index=False))
    log(f"rest < 0 in {int((q['rest'] < 0).sum())} of 15 | total < 0 in {int((q['total'] < 0).sum())} of 15 | "
        f"B_SC < 0 in {int((q['B_SC'] < 0).sum())} of 15 | B_AC < 0 in {int((q['B_AC'] < 0).sum())} of 15")

    lv = []
    for ds, z in lev.groupby("dataset", sort=False):
        S = z.sort_values("deployment")["S"].to_numpy()
        lv.append(dict(dataset=ds, deployments=len(z), sd_S=S.std(ddof=1), sd_N_O=z["N_O"].std(ddof=1), sd_N_E=z["N_E"].std(ddof=1),
                       mean_N_O=z["N_O"].mean(), N_O_positive=int((z["N_O"] > 0).sum()),
                       sign_changes_S=int((np.sign(S[1:]) != np.sign(S[:-1])).sum())))
    lv = pd.DataFrame(lv)
    lv.to_csv(out / "c_levels.csv", index=False)
    print()
    log("Table 5.  level errors of AC over the deployments")
    print(lv.round(4).to_string(index=False))

    print()
    f = results / "r3"
    for name in DEV:
        p = f / name / "r3_diffs.csv"
        if not p.exists():
            log(f"check against R3: {SHORT[name]} has no r3_diffs.csv")
            continue
        r = pd.read_csv(p.with_name("r3_methods.csv"))
        old = {a: float(r[(r["group"] == "Qn") & (r["method"] == a)].iloc[0]["MSE"]) for a in ("AC", "SC")}
        now = sc[(sc["dataset"] == SHORT[name]) & (sc["target"] == 0) & (sc["group"] == "N")].iloc[0]
        log(f"check against R3 ({SHORT[name]}, target 0, newcomers): AC {now['MSE_AC']:.4f} now, {old['AC']:.4f} then | "
            f"SC {now['MSE_SC']:.4f} now, {old['SC']:.4f} then")
    log(f"TABLES OK - saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    results = Path(a.results)
    need = [results / "r5" / "dev" / d / "r5_decisions.json" for d in DEV] + [results / "r5" / "blind" / d / "b_sc.csv" for d in BLIND]
    missing = [str(f) for f in need if not f.exists()]
    if missing:
        raise FileNotFoundError("missing: " + "; ".join(missing))
    out = results / "c"
    out.mkdir(parents=True, exist_ok=True)
    for name in DEV:
        log(f"=== {SHORT[name]}: missing intervals ===")
        fill_dev(name, Path(a.processed), results, out)
    tables(results, out)


if __name__ == "__main__":
    sys.exit(main())
