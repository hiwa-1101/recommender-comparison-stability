"""
b_blind.py - test B: one evaluation on two datasets that were never opened (registered before download).

  Movies_and_TV            same source as before, untouched
  Google Local, Alabama    another source.  State rule, fixed before any file was opened: the first state in
                           alphabetical order whose complete review file holds 5 to 15 million reviews.
Nothing is tuned.  Pipeline, groups, hyperparameters, AC+P and R5 are the frozen r4_rehearsal.py,
r5_contrast.py and r4_gpu.py.  R5 was rejected on the development data and is only reported.
Targets s = 0, 1, 2 with deployments -6 ... 2 (nine per dataset).

Claims, tested in each dataset (all rows unless stated; 95% user bootstrap)
  H1  SC, the combiner fitted on the 5-core rows, is worse for newcomers: CI upper of MSE(AC) - MSE(SC) < 0 on N, all 3 targets
  H2  the newcomer contrast is steadier than the common shock: sd(N - O) < sd(S) over the 9 deployments
  H3  the last deployment's error is no reliable correction: CI upper of LAST - AC is not < 0 in at least 1 of 3 targets
Claim over both datasets together
  H4  AC+P helps: mean(AC+P - AC) < 0 over the 6 targets and CI upper < 0 in at least 4 of 6
Reported: R5 - AC, MEAN - AC, AC3 - AC, and the level ceiling sum_g pi_g B_g^2 / MSE(AC).
A failed claim is reported as failed.  No second run, no third dataset, no new method.

  python b_blind.py --prepare --root D --processed P       builds raw_clean; prints counts, never ratings
  python b_blind.py --lock    --results R
  python b_blind.py --run     --processed P --results R    once per dataset; finished deployments are cached
  python b_blind.py --verdict --results R
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import prepare_data as PD
import r4_rehearsal as R4
import r5_contrast as R5

MOVIES, GOOGLE = "amazon_movies_and_tv", "google_local_alabama"
NAMES, TARGETS = [MOVIES, GOOGLE], [0, 1, 2]
SEED = 42
FROZEN = {"r4_rehearsal.py": "961247a46667d73dc07ff4913e2b93b667e9794457844a5694f3e15052f9dc24",
          "r5_contrast.py": "bede2ae0656f63b06bb4eb40e58af946e7c97410d3d11d7af26fedf525c1e372",
          "r4_gpu.py": "0acbee241123218f20948a775bb90dc52ef563beb4104b475fbbbf9a320add43"}
log = R4.log


def load_google(root, cfg):
    """Item text = name, description, category.  avg_rating and num_of_reviews are skipped: they contain the future."""
    user, item, rating, ts = [], [], [], []
    for n, r in enumerate(PD._iter_jsonl_gz(root / cfg["review"]), 1):
        if r.get("user_id") is None or r.get("rating") is None or r.get("time") is None:
            continue
        user.append(str(r["user_id"]))
        item.append(r["gmap_id"])
        rating.append(float(r["rating"]))
        ts.append(int(r["time"]))
        if n % 1_000_000 == 0:
            log(f"   reviews read: {n:,}")
    df = pd.DataFrame(dict(user=user, item=item, rating=rating, ts=ts))
    ms = df["ts"].median() > 1e11                       # sources disagree on the unit: decide by magnitude
    log(f"   time unit: {'milliseconds' if ms else 'seconds'}")
    if ms:
        df["ts"] //= 1000
    df = df[df["rating"].between(1, 5)].reset_index(drop=True)
    keep, ids, text = set(df["item"].unique()), [], []
    for r in PD._iter_jsonl_gz(root / cfg["meta"]):
        if r.get("gmap_id") in keep:
            ids.append(r["gmap_id"])
            text.append(" ".join(PD._as_text(r.get(k)) for k in ("name", "description", "category")).strip())
    return df, pd.DataFrame(dict(item=ids, text=text)).drop_duplicates("item", keep="first")


PD.LOADERS["google"] = load_google
PD.DATASETS[MOVIES] = dict(kind="amazon", review="amazon2023/Movies_and_TV.jsonl", meta="amazon2023/meta_Movies_and_TV.jsonl",
                           core=5, years_window=None)
PD.DATASETS[GOOGLE] = dict(kind="google", review="google2021/review-Alabama.json.gz", meta="google2021/meta-Alabama.json.gz",
                           core=5, years_window=None)


def prepare(name, root, processed):
    from manifest import write_json
    from protocol import build_raw, time_boundaries
    d = processed / name / "raw"
    if (d / "boundaries.json").exists():
        return log(f"   {name}: already prepared")
    t = time.time()
    R = build_raw(name, root, SEED)
    raw, b = R["raw"], time_boundaries(R["raw"])
    d.mkdir(parents=True, exist_ok=True)
    raw[["row_id", "user", "item", "rating", "ts", "heldout"]].to_parquet(d / "raw_clean.parquet", index=False)
    R["items"].to_parquet(d / "items.parquet", index=False)
    write_json(dict(boundaries=b), d / "boundaries.json")
    day = lambda x: time.strftime("%Y-%m-%d", time.gmtime(int(x)))  # noqa: E731
    log(f"   {name}: {len(raw):,} rows | {raw['user'].nunique():,} users | {raw['item'].nunique():,} items | items with text "
        f"{(R['items']['text'].str.len() > 0).mean():.2f} | {day(raw['ts'].min())} to {day(raw['ts'].max())} | "
        f"t0 {day(b['t_val'])} t1 {day(b['t_valB'])} t2 {day(b['t_test'])} ({time.time() - t:.0f}s)")


def hashes():
    here = Path(__file__).resolve().parent
    return {f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in list(FROZEN) + ["b_blind.py"]}


def sc_against_ac(name, processed, results, out):
    """SC under R3's clean rule: the rows of (t0, t1] that survive the 5-core filter applied to rows <= t1."""
    import r1_replay as R1
    from protocol import k_core
    D = R4.prepare(name, processed, results, max(TARGETS))
    rows = []
    for s in TARGETS:
        t1 = D["B"][s][1]
        past = D["W"][D["W"]["ts"] <= t1].reset_index(drop=True)
        val, w = R4.deployment(D, s)
        core = val[val["row_id"].isin(k_core(past, D["k"])["rows"])].reset_index(drop=True)
        p = R1.predict(R1.fit(core, D["hp"]), w)[0]
        y, ac, g, u = w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["grp"].to_numpy(), w["user"].to_numpy()
        for q in ["all"] + R4.GROUPS:
            mk = np.ones(len(y), bool) if q == "all" else g == q
            est, lo, hi = R1.user_boot_diff(u[mk], (y[mk] - ac[mk]) ** 2, (y[mk] - p[mk]) ** 2, R1.SEED)
            rows.append(dict(target=s, group=q, n=int(mk.sum()), sc_rows=len(core), ac_rows=len(val),
                             MSE_SC=float(np.mean((y[mk] - p[mk]) ** 2)), B_SC=float((y[mk] - p[mk]).mean()),
                             MSE_AC=float(np.mean((y[mk] - ac[mk]) ** 2)), B_AC=float((y[mk] - ac[mk]).mean()), est=est, lo=lo, hi=hi))
    rows = pd.DataFrame(rows)
    rows.to_csv(out / "b_sc.csv", index=False)
    print(rows.round(4).to_string(index=False))


def run(processed, results):
    import combiners as C
    import r4_gpu
    lock = results / "b" / "LOCK.json"
    if not lock.exists() or json.loads(lock.read_text(encoding="utf-8"))["code"] != hashes():
        raise RuntimeError("run --lock first; the files must not change after it")
    if not r4_gpu.torch.cuda.is_available():
        raise RuntimeError("PyTorch does not see the GPU")
    C.AnchoredResidualGate.fit = r4_gpu.gpu_fit
    for name in NAMES:
        out = results / "r5" / "blind" / name
        log(f"=== {name} (blind) ===")
        if not (out / "r5_decisions.json").exists():
            R5.run(name, processed, results, TARGETS, "blind")
        if not (out / "b_sc.csv").exists():
            log("   SC against AC (est = AC - SC)")
            sc_against_ac(name, processed, results, out)
        log(f"   {name}: done")


def verdict(results):
    acp = []
    for name in NAMES:
        d = results / "r5" / "blind" / name
        sc, df, lv = pd.read_csv(d / "b_sc.csv"), pd.read_csv(d / "r5_diffs.csv"), pd.read_csv(d / "r5_levels.csv")
        me = pd.read_csv(d / "r5_methods.csv")
        if set(sc["target"]) != set(TARGETS) or set(df["target"]) != set(TARGETS) or len(lv) != 9:
            raise RuntimeError(f"{name}: incomplete results")
        n = sc[sc["group"] == "N"]
        log(f"{name} H1 AC - SC on newcomers {n['est'].round(4).tolist()} upper {n['hi'].round(4).tolist()}: {bool((n['hi'] < 0).all())}")
        a, b = lv["N_O"].std(ddof=1), lv["S"].std(ddof=1)
        log(f"{name} H2 sd(N - O) {a:.3f} against sd(S) {b:.3f} | mean N - O {lv['N_O'].mean():+.3f}: {bool(a < b)}")
        la = pd.read_csv(d / "b_last.csv")
        log(f"{name} H3 LAST - AC {la['est'].round(4).tolist()} upper {la['hi'].round(4).tolist()}: {bool((la['hi'] >= 0).any())}")
        x = df[(df["group"] == "all") & (df["diff"] == "AC+P - AC")]
        acp.append(x)
        r5 = df[(df["group"] == "all") & (df["diff"] == "R5 - AC")]
        log(f"{name} reported: AC+P - AC {x['est'].round(4).tolist()} | R5 - AC {r5['est'].round(4).tolist()}")
        for s in TARGETS:
            q = lv[lv["deployment"] == s].iloc[0]
            c = sum(q[f"pi_{g}"] * q[g] ** 2 for g in R4.GROUPS)
            m = float(me[(me["target"] == s) & (me["group"] == "all") & (me["method"] == "AC")].iloc[0]["MSE"])
            log(f"{name} target {s:+d} level ceiling {c:.4f} = {100 * c / m:.2f}% of MSE(AC)")
    x = pd.concat(acp)
    log(f"H4 mean AC+P - AC {x['est'].mean():+.5f} | CI upper < 0 in {int((x['hi'] < 0).sum())} of 6: "
        f"{bool(x['est'].mean() < 0 and (x['hi'] < 0).sum() >= 4)}")


def last_against_ac(processed, results):
    """R5.run saves no LAST - AC interval, so it is computed here from the same cached predictions and the same shift."""
    import r1_replay as R1
    for name in NAMES:
        out = results / "r5" / "blind" / name
        if (out / "b_last.csv").exists():
            continue
        D, lev, rows = R4.prepare(name, processed, results, max(TARGETS)), {}, []
        for s in [t - 1 for t in TARGETS]:
            w = R4.deployment(D, s)[1]
            g, y, p, u = w["grp"].to_numpy(), w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["user"].to_numpy()
            lev[s] = [R4.coefficients(y[g == q], p[g == q], u[g == q]) for q in R4.GROUPS]
        for s in TARGETS:
            w = R4.deployment(D, s)[1]
            y, p, g = w["rating"].to_numpy(float), w["AC"].to_numpy(float), w["grp"].to_numpy()
            ok = all(q is not None for q in lev[s - 1])
            q = R5.shift(p, g, [z["c0"] for z in lev[s - 1]] if ok else [0.0] * 3)
            est, lo, hi = R1.user_boot_diff(w["user"].to_numpy(), (y - q) ** 2, (y - p) ** 2, R1.SEED)
            rows.append(dict(target=s, est=est, lo=lo, hi=hi))
        pd.DataFrame(rows).to_csv(out / "b_last.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("prepare", "lock", "run", "verdict"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--root", default="datasets")
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    processed, results = Path(a.processed), Path(a.results)
    h = hashes()
    changed = [f for f in FROZEN if h[f] != FROZEN[f]]
    if changed:
        raise RuntimeError(f"these files are not the registered versions: {changed}")
    if a.prepare:
        for name in NAMES:
            log(f"=== {name}: preparing ===")
            prepare(name, Path(a.root), processed)
        log("PREPARE OK")
    elif a.lock:
        f = results / "b" / "LOCK.json"
        if f.exists():
            raise RuntimeError(f"already locked: {f}")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(dict(code=h, time=time.strftime("%Y-%m-%d %H:%M:%S"))), encoding="utf-8")
        log(f"locked: {f}")
    elif a.run:
        run(processed, results)
        last_against_ac(processed, results)
        log("RUN OK")
    elif a.verdict:
        verdict(results)
    else:
        ap.error("choose --prepare, --lock, --run or --verdict")


if __name__ == "__main__":
    sys.exit(main())
