"""
c_twoway.py - do the reversals survive when items are resampled as well as users?  (rules written before any run)

The intervals of c_tables.py resample users only.  Ratings of one item are also dependent, so those intervals may be
too narrow.  This script repeats three of the five comparisons with a two-way interval.  Nothing is trained or fitted:
  LAST, MEAN   AC plus constants from past deployments, rebuilt from the cached windows
  AC+P         AC plus the stored constant m0 on newcomers (r5_decisions.json)
AC - SC and AC3 - AC are not covered: their predictions were not saved, and test B is not fitted again.

Main interval   pigeonhole bootstrap: users and items are resampled independently, a row gets weight w_user * w_item,
                1000 draws, 95% percentile interval.  It tends to be conservative (too wide rather than too narrow).
Check           two-way cluster variance  V_user + V_item - V_pair, interval est +- 1.96 SE.
Both treat the corrections and the predictions of AC as fixed.  Definitions of significant, reversal, strict,
not repeated and between/within are those of c_tables.py, imported unchanged.

Reading, fixed now (all rows; main interval)
  HOLDS      LAST - AC still reverses in at least 2 of its 3 datasets (VG, Toys, CDs)
  WEAKENED   it reverses in 1
  FAILS      it reverses in none: the paper may no longer say that significant results reverse
Whatever comes out, the paper reports the user interval and the two-way interval side by side.
No verdict of R3, R4, R5 or test B changes.  Kindle_Store and the closed test parts stay closed.

  python c_twoway.py --processed P --results R
Output: results/c/{c_twoway_long, c_twoway_reversals, c_twoway_variation}.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import c_tables as C
import r4_rehearsal as R4
import r5_contrast as R5

METHODS, DRAWS, SEED = ["LAST", "MEAN", "AC+P"], 1000, 42
log = R4.log


def window(name, s, processed):
    f = processed / name / "r4" / R4.VERSION / f"s{s:+d}" / "win.parquet"
    if not f.exists():
        raise FileNotFoundError(f"cached window is missing, nothing is trained here: {f}")
    return pd.read_parquet(f, columns=["user", "item", "rating", "grp", "AC"])


def differences(name, stage, processed, results):
    """Yields target, frame, and squared-error differences (method - AC), rows x 3."""
    d = results / "r5" / stage / name
    saved = pd.read_csv(d / "r5_methods.csv")
    dec = json.loads((d / "r5_decisions.json").read_text(encoding="utf-8"))["decisions"]
    lev = {}
    for s in range(R4.S_FIRST, max(C.TARGETS[name])):
        w = window(name, s, processed)
        g, y, p, u = w["grp"].to_numpy(), w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["user"].to_numpy()
        lev[s] = [R4.coefficients(y[g == q], p[g == q], u[g == q]) for q in R4.GROUPS]
    level = lambda qs: [float(np.mean([lev[q][i]["c0"] for q in qs])) if qs else 0.0 for i in range(3)]  # noqa: E731
    for s in C.TARGETS[name]:
        w = window(name, s, processed)
        y, ac, g = w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["grp"].to_numpy()
        prev = [q for q in range(s - 1, s - 1 - R4.K_MAX_PAST, -1) if q >= R4.S_FIRST]
        ok = [q for q in prev if all(x is not None for x in lev[q])]
        P = {"LAST": R5.shift(ac, g, level(prev[:1] if prev[0] in ok else [])), "MEAN": R5.shift(ac, g, level(ok)),
             "AC+P": np.where(g == "N", ac + float(dec[str(s)]["acp"]["m0"]), ac)}
        for m, p in list(P.items()) + [("AC", ac)]:
            was = float(saved[(saved["target"] == s) & (saved["group"] == "all") & (saved["method"] == m)].iloc[0]["MSE"])
            now = float(np.mean((y - p) ** 2))
            if abs(now - was) > 1e-7:
                raise RuntimeError(f"{name} {s:+d} {m}: MSE {now:.9f} here, {was:.9f} in the R5 output")
        yield s, w, np.column_stack([(y - P[m]) ** 2 - (y - ac) ** 2 for m in METHODS]), float(np.mean((y - ac) ** 2))


def two_way(user, item, D):
    """D: rows x comparisons.  Returns estimates, pigeonhole limits, and the three standard errors."""
    n = len(D)
    iu, U = pd.factorize(user)
    ii, V = pd.factorize(item)
    order = np.argsort(ii, kind="stable")                # rows of one item together: faster lookups
    iu, ii, D = iu[order], ii[order], D[order]
    nu, ni = len(U), len(V)
    est = D.mean(axis=0)
    rng, draws = np.random.default_rng(SEED), np.empty((DRAWS, D.shape[1]))
    for k in range(DRAWS):
        wu = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)
        wi = np.bincount(rng.integers(0, ni, ni), minlength=ni).astype(float)
        w = wu[iu] * wi[ii]
        draws[k] = (w @ D) / w.sum()
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    e = D - est
    pair = pd.factorize(iu.astype(np.int64) * ni + ii)[0]
    var = lambda idx: np.array([(np.bincount(idx, weights=e[:, j]) ** 2).sum() for j in range(e.shape[1])]) / n ** 2  # noqa: E731
    vu, vi, vp = var(iu), var(ii), var(pair)
    both = np.maximum(vu + vi - vp, np.maximum(vu, vi))
    return est, lo, hi, np.sqrt(vu), np.sqrt(vi), np.sqrt(both), nu, ni


def counts(x, label):
    rows = []
    for m in METHODS:
        q = x[x["comparison"] == f"{m} - AC"]
        for col in ("sig", "strict"):
            rows.append(dict(interval=label, comparison=f"{m} - AC", rule=col, **C.reversals(q, col)))
    return rows


def run(processed, results):
    out = results / "c"
    user = pd.read_csv(out / "c_long.csv")
    user = user[(user["group"] == "all") & user["comparison"].isin([f"{m} - AC" for m in METHODS])]
    rows = []
    for name in C.DEV + C.BLIND:
        t = time.time()
        for s, w, D, mse in differences(name, "dev" if name in C.DEV else "blind", processed, results):
            est, lo, hi, su, si, sb, nu, ni = two_way(w["user"].to_numpy(), w["item"].to_numpy(), D)
            top = float(w["item"].value_counts(normalize=True).iloc[0])
            for j, m in enumerate(METHODS):
                q = user[(user["dataset"] == C.SHORT[name]) & (user["target"] == s) & (user["comparison"] == f"{m} - AC")].iloc[0]
                if abs(q["est"] - est[j]) > 1e-7:
                    raise RuntimeError(f"{name} {s:+d} {m}: estimate {est[j]:.9f} here, {q['est']:.9f} in c_long.csv")
                rows.append(dict(dataset=C.SHORT[name], target=s, comparison=f"{m} - AC", est=est[j], user_lo=q["lo"], user_hi=q["hi"],
                                 lo=lo[j], hi=hi[j], cl_lo=est[j] - 1.96 * sb[j], cl_hi=est[j] + 1.96 * sb[j], se_user=su[j],
                                 se_item=si[j], se_both=sb[j], n=len(w), users=nu, items=ni, top_item_share=top, MSE_AC=mse))
        log(f"   {C.SHORT[name]}: done ({time.time() - t:.0f}s)")
    x = pd.DataFrame(rows)
    if len(x) != 45 or x.isna().any().any():
        raise RuntimeError("the table is incomplete")
    x.to_csv(out / "c_twoway_long.csv", index=False)

    kinds = {"user": ("user_lo", "user_hi"), "two-way": ("lo", "hi"), "cluster": ("cl_lo", "cl_hi")}
    view = {k: C.signs(x[["dataset", "target", "comparison", "est", "MSE_AC"]].assign(lo=x[a], hi=x[b])) for k, (a, b) in kinds.items()}
    log("Table A.  est, user interval, two-way interval; * = interval excludes 0")
    for m in METHODS:
        print(f"\n{m} - AC on all")
        for i in x.index[x["comparison"] == f"{m} - AC"]:
            r, star = x.loc[i], {k: "*" if v.loc[i, "sig"] else " " for k, v in view.items()}
            print(f"  {r['dataset']:7s}{int(r['target']):+d}: {r['est']:+.4f}  user [{r['user_lo']:+.4f}, {r['user_hi']:+.4f}]{star['user']}"
                  f"  two-way [{r['lo']:+.4f}, {r['hi']:+.4f}]{star['two-way']}  cluster [{r['cl_lo']:+.4f}, {r['cl_hi']:+.4f}]{star['cluster']}")

    rev = pd.DataFrame([r for k, v in view.items() for r in counts(v, k)])
    rev.to_csv(out / "c_twoway_reversals.csv", index=False)
    print()
    log("Table B.  reversals (15 targets, 5 datasets, 10 neighbour pairs per row)")
    print(rev.sort_values(["rule", "comparison"], kind="stable").to_string(index=False))
    tot = rev.groupby(["rule", "interval"], sort=False)[["significant", "datasets_reversed", "neighbour_reversals", "first_significant",
                                                         "not_repeated"]].sum()
    log("three comparisons together (of 45 results, 15 cells and 30 neighbour pairs)")
    print(tot.to_string())

    var = pd.DataFrame([dict(interval=k, comparison=f"{m} - AC", **C.variation(v[v["comparison"] == f"{m} - AC"]))
                        for k, v in view.items() for m in METHODS])
    var.to_csv(out / "c_twoway_variation.csv", index=False)
    print()
    log("Table C.  variation between targets against the standard error")
    print(var[["interval", "comparison", "sd_between_targets", "se_bootstrap", "ratio"]].round(5).to_string(index=False))

    print()
    log("Table D.  users, items and standard errors")
    q = x.assign(widening=(x["hi"] - x["lo"]) / (x["user_hi"] - x["user_lo"]))
    print(q[["dataset", "target", "comparison", "n", "users", "items", "top_item_share", "se_user", "se_item", "se_both", "widening"]]
          .round(5).to_string(index=False))

    r = rev[(rev["interval"] == "two-way") & (rev["comparison"] == "LAST - AC") & (rev["rule"] == "sig")].iloc[0]
    k = int(r["datasets_reversed"])
    print()
    log(f"LAST - AC reverses in {k} datasets under the two-way interval ({r['which']}): "
        + ("HOLDS" if k >= 2 else "WEAKENED" if k == 1 else "FAILS"))
    log(f"TWOWAY OK - saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    if not (Path(a.results) / "c" / "c_long.csv").exists():
        raise FileNotFoundError("run c_tables.py first")
    run(Path(a.processed), Path(a.results))


if __name__ == "__main__":
    sys.exit(main())
