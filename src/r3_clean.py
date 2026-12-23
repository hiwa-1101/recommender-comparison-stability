"""
r3_clean.py
===========
R3: corrected re-run of Newcomer-Phase Replay.  Registered BEFORE any run of this script.

Why.  In R2, SC / RC / RC+P used base models trained on FS1, whose 5-core filter counts events of the
whole log (also after t1), while AC used other base models (SFK).  Here every filter sees only data
that exist at the deployment start it belongs to, and all methods share the same base models.

Design (the only changes against R2)
  1. Filter at origin j: 5-core on non-held-out rows with ts <= t1(j), then split at t0(j).
     j = 0 is the deployed system.  t0, t1, t2 are the same quantiles as in R2
     (shifted quantiles are rounded, so a boundary can differ from R2 by one row).
  2. One base-model set per origin, used by every method.  Hyperparameters: phase2/MSF (tuned on a
     filter that sees the training window only).  Combiner hyperparameters: --hp-from, unchanged.
  3. Combiner training sets, all from (t0, t1]:
       SC = rows that survive the j = 0 filter          AC = all rows
       RC = SC rows + replay rows of origins 0-3 (gamma = 0.5, rho = 1, as in R2)
  4. Prior: leave-out by label group.  When c_j is estimated, rows of R_j are ALSO removed from the
     base training set (in R2 a few val-A newcomers that survived the filter stayed in it).
     The same rule gives SC+P and AC+P (AC+P is new).
  gamma, rho, origins, evaluation rows, groups and bootstrap are those of R2.  test stays locked.

Status.  The deployment-window labels were already used in R2, so R3 is a CORRECTION, not a new blind
confirmation, and must be reported that way whatever the result.

Decision rules (95% user-bootstrap upper bound)
  Toys and Games:
    P1  Qn: MSE(RC+P) - MSE(AC) < 0
    P2  Qe: MSE(RC)   - MSE(AC) < 0
    P3  Qe: MSE(RC)   - MSE(SC) <= 0.005
    P4  Qn: |B(RC)| <= 0.5 |B(SC)|  and  MSE(RC) - MSE(SC) < 0
  CDs and Vinyl (negative control):
    N1  |m0| <= 0.10
    N2  Qn: MSE(RC+P) - MSE(RC) <= 0.005
    N3  Qn and Qe: MSE(RC) - MSE(SC) <= 0.005
  Reading:
    P1-P4 pass          the paper's claim stands, with the R3 numbers.
    P1 fails            no claim of beating AC on newcomers.
    P2 fails            no claim of beating AC on established users.
    P3 or P4 fails      the corresponding claim against SC is dropped.
    N1-N3 not all pass  no no-harm claim.
  Secondary, reported whatever they show: RC+P - AC+P and RC+P - SC+P on Qn; groups Qo and all.
  Video Games is development data and is reported only.

Usage (from the repository root)
  python src/r3_clean.py --datasets amazon_video_games --hp-from amazon_video_games --check
  python src/r3_clean.py --datasets amazon_video_games --hp-from amazon_video_games
Output: processed/<ds>/r3/*.parquet (cache), results/r3/<ds>/{r3_methods.csv, r3_diffs.csv, r3_decisions.json}
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import combiners as C
import r1_replay as R1
from base_phase2 import COLS, BaseSet
from manifest import write_json
from prepare_data import DATASETS
from protocol import k_core

ORIGINS = [0, 1, 2, 3]
GAMMA, RHO = 0.5, 1.0
log = R1.log


def bounds(ts_sorted, j):
    """R1.bounds with the shifted quantile rounded: 0.775 - 0.075 is 0.7000000000000001 in floating
    point, which can move a boundary by one row and break t1(1) = t0."""
    q = lambda x: R1.q_ts(ts_sorted, round(x - R1.STEP * j, 6))  # noqa: E731
    return dict(t_val=q(R1.Q_VAL), t_valB=q(R1.Q_VALB), t_test=q(R1.Q_TEST))


def load(name, processed, results, hp_from):
    pdir = processed / name
    need = dict(raw=pdir / "raw" / "raw_clean.parquet", items=pdir / "raw" / "items.parquet",
                base_hp=pdir / "phase2" / "MSF" / "hyperparams.json",
                comb_hp=results / "gating" / hp_from / "dev_cold" / "config.json")
    missing = [str(p) for p in need.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing: " + "; ".join(missing))
    raw = pd.read_parquet(need["raw"])
    items = pd.read_parquet(need["items"])
    with open(need["base_hp"], encoding="utf-8") as f:
        base_hp = json.load(f)["hp"]
    return pdir, raw, items, base_hp, C.load_legacy_config(need["comb_hp"])


def split_at(W, first_ts, b, k):
    """Everything known at t1(j): filter first, then split at t0(j)."""
    t0, t1, t2 = b["t_val"], b["t_valB"], b["t_test"]
    past = W[W["ts"] <= t1].reset_index(drop=True)
    core = past[past["row_id"].isin(k_core(past, k)["rows"])]
    train = core[core["ts"] <= t0][COLS].reset_index(drop=True)
    val_core_ids = core.loc[core["ts"] > t0, "row_id"].to_numpy()
    window = W[(W["ts"] > t1) & (W["ts"] <= t2)]
    new = window[window["user"].map(first_ts).to_numpy() > t1][COLS].reset_index(drop=True)
    assert len(train) and int(train["ts"].max()) <= t0 and int(core["ts"].max()) <= t1
    return train, val_core_ids, window[COLS].reset_index(drop=True), new


def cached(path, make):
    if path.exists():
        log(f"   cache: {path.name}")
        return pd.read_parquet(path)
    df = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def fit_pred(base, reps, hp, targets):
    """Combiner on base rows plus weighted replay rows; predictions for each target frame."""
    base = base[R1.ARRAY_COLS]
    if reps:
        js = sorted(reps)
        s = np.array([GAMMA ** j for j in js], float)
        s /= s.sum()
        df = pd.concat([base] + [reps[j][R1.ARRAY_COLS] for j in js], ignore_index=True)
        w = np.concatenate([np.ones(len(base))] +
                           [np.full(len(reps[j]), RHO * len(base) * q / len(reps[j])) for j, q in zip(js, s)])
        m = R1.fit(df, hp, w)
    else:
        m = R1.fit(base.reset_index(drop=True), hp)
    return [R1.predict(m, t)[0] for t in targets]


def prior(base, rep, group, hp, use_replay):
    """gamma-weighted mean of c_j; R_j's labels never enter the fit that scores R_j."""
    c, done = {}, {}
    for j in ORIGINS:
        key = tuple(group[j])
        if key not in done:
            out = set().union(*[set(rep[k]["row_id"].tolist()) for k in key])
            b = base[~base["row_id"].isin(out)]
            reps = {k: rep[k] for k in ORIGINS if k not in key} if use_replay else {}
            done[key] = dict(zip(key, fit_pred(b, reps, hp, [rep[k] for k in key])))
        c[j] = float((rep[j]["rating"].to_numpy(float) - done[key][j]).mean())
    g = np.array([GAMMA ** j for j in ORIGINS], float)
    return float((g / g.sum()) @ np.array([c[j] for j in ORIGINS])), c


def run(name, processed, results, hp_from, check):
    t_start = time.time()
    pdir, raw, items, base_hp, hp = load(name, processed, results, hp_from)
    k = DATASETS[name]["core"]
    ts_sorted = np.sort(raw["ts"].to_numpy(np.int64))
    B = {j: bounds(ts_sorted, j) for j in ORIGINS}
    with open(pdir / "raw" / "boundaries.json", encoding="utf-8") as f:
        saved = json.load(f)["boundaries"]
    if any(B[0][x] != saved[x] for x in ("t_val", "t_valB", "t_test")):
        raise RuntimeError(f"deployment boundaries differ from boundaries.json: {B[0]} vs {saved}")
    if B[1]["t_valB"] != B[0]["t_val"] or B[1]["t_test"] != B[0]["t_valB"]:
        raise RuntimeError(f"origin 1 does not line up with the validation window: {B[0]} vs {B[1]}")
    first_ts = raw.groupby("user")["ts"].min()
    W = raw[raw["heldout"] == ""].reset_index(drop=True)
    t0, t1 = B[0]["t_val"], B[0]["t_valB"]

    S = {}
    for j in ORIGINS:
        S[j] = split_at(W, first_ts, B[j], k)
        log(f"   origin {j}: train {len(S[j][0]):,} | newcomer rows in the window after t1(j) {len(S[j][3]):,}")
    train0, val_core_ids, E_rows, _ = S[0]
    A_rows = W[(W["ts"] > t0) & (W["ts"] <= t1)][COLS].reset_index(drop=True)
    log(f"   SC rows {len(val_core_ids):,} | AC rows {len(A_rows):,} | evaluation rows {len(E_rows):,}")
    log(f"   base hp (MSF): {base_hp}")
    if check:
        log("   CHECK OK: nothing was fitted")
        return

    cdir = pdir / "r3"
    fA, fE = cdir / "valA.parquet", cdir / "valB.parquet"
    if fA.exists() and fE.exists():
        A, E = pd.read_parquet(fA), pd.read_parquet(fE)
        log("   cache: valA, valB")
    else:
        log("   base models, origin 0 ...")
        bs = BaseSet(train0, items, base_hp)
        A, E = bs.predict(A_rows, train0), bs.predict(E_rows, train0)
        cdir.mkdir(parents=True, exist_ok=True)
        A.to_parquet(fA, index=False)
        E.to_parquet(fE, index=False)
        del bs
    rep = {0: A[A["user"].map(first_ts).to_numpy() > t0].reset_index(drop=True)}
    for j in (1, 2, 3):
        tr, _, _, new = S[j]
        log(f"   base models, origin {j} ...")
        rep[j] = cached(cdir / f"replay_j{j}.parquet", lambda: BaseSet(tr, items, base_hp).predict(new, tr))
    ids = {j: set(rep[j]["row_id"].tolist()) for j in ORIGINS}
    if ids[0] != ids[1]:
        raise RuntimeError("origins 0 and 1 should hold the same rows")
    if max(int(rep[j]["ts"].max()) for j in ORIGINS) > t1:
        raise RuntimeError("leakage: replay label later than t1")
    group = {j: [q for q in ORIGINS if q == j or ids[j] & ids[q]] for j in ORIGINS}

    sc = A[A["row_id"].isin(val_core_ids)].reset_index(drop=True)
    y, users = E["rating"].to_numpy(float), E["user"].to_numpy()
    n_pre = raw[raw["ts"] <= t0].groupby("user").size()
    qn = E["user"].map(first_ts).to_numpy() > t1
    qe = E["user"].map(n_pre).fillna(0).to_numpy() >= R1.EST_MIN
    G = {"Qn": qn, "Qe": qe, "Qo": ~qn & ~qe, "all": np.ones(len(E), bool)}

    log("   combiners SC, AC, RC ...")
    P = {"SC": fit_pred(sc, {}, hp, [E])[0], "AC": fit_pred(A, {}, hp, [E])[0], "RC": fit_pred(sc, rep, hp, [E])[0]}
    pri = {}
    for m, base, use in (("SC", sc, False), ("AC", A, False), ("RC", sc, True)):
        log(f"   prior for {m} ...")
        m0, c = prior(base, rep, group, hp, use)
        pri[m] = dict(m0=m0, c_j=c)
        P[m + "+P"] = P[m] + m0 * qn
        log(f"   {m}: m0 {m0:+.3f} | c_j " + " ".join(f"{j}:{c[j]:+.3f}" for j in ORIGINS))

    rows, diffs = [], []
    pairs = [("RC+P", "AC"), ("RC+P", "SC"), ("RC+P", "RC"), ("RC+P", "AC+P"), ("RC+P", "SC+P"), ("RC", "AC"), ("RC", "SC")]
    for g, mk in G.items():
        sq = {m: (y[mk] - p[mk]) ** 2 for m, p in P.items()}
        for m, p in P.items():
            bias = float((y[mk] - p[mk]).mean())
            mse = float(sq[m].mean())
            rows.append(dict(group=g, method=m, n=int(mk.sum()), MSE=mse, B=bias, level=bias ** 2, shape=mse - bias ** 2))
        for a, b in pairs:
            est, lo, hi = R1.user_boot_diff(users[mk], sq[a], sq[b], R1.SEED)
            diffs.append(dict(group=g, diff=f"{a} - {b}", n=int(mk.sum()), est=est, lo=lo, hi=hi))
    rows, diffs = pd.DataFrame(rows), pd.DataFrame(diffs)
    out = results / "r3" / name
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "r3_methods.csv", index=False)
    diffs.to_csv(out / "r3_diffs.csv", index=False)

    hi = lambda g, d: float(diffs[(diffs["group"] == g) & (diffs["diff"] == d)].iloc[0]["hi"])  # noqa: E731
    bn = lambda m: abs(float(rows[(rows["group"] == "Qn") & (rows["method"] == m)].iloc[0]["B"]))  # noqa: E731
    rules = {}
    if name == "amazon_toys_and_games":
        rules = dict(P1=hi("Qn", "RC+P - AC") < 0, P2=hi("Qe", "RC - AC") < 0, P3=hi("Qe", "RC - SC") <= 0.005,
                     P4=bn("RC") <= 0.5 * bn("SC") and hi("Qn", "RC - SC") < 0)
    elif name == "amazon_cds_and_vinyl":
        rules = dict(N1=abs(pri["RC"]["m0"]) <= 0.10, N2=hi("Qn", "RC+P - RC") <= 0.005,
                     N3=hi("Qn", "RC - SC") <= 0.005 and hi("Qe", "RC - SC") <= 0.005)
    rules = {a: bool(b) for a, b in rules.items()}
    write_json(dict(dataset=name, rules=rules, priors=pri, gamma=GAMMA, rho=RHO, base_hp=base_hp, hp_from=hp_from,
                    n_sc=int(len(sc)), n_ac=int(len(A)), n_replay={j: int(len(rep[j])) for j in ORIGINS},
                    elapsed_s=round(time.time() - t_start, 1)), out / "r3_decisions.json")
    print(rows.round(4).to_string(index=False))
    print(diffs.round(4).to_string(index=False))
    log(f"   rules: {rules or 'reported only'} | saved to {out} ({time.time() - t_start:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default="processed")
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--hp-from", required=True)
    ap.add_argument("--check", action="store_true", help="load files and count rows; fit nothing")
    a = ap.parse_args()
    for ds in a.datasets:
        log(f"=== {ds} ===")
        run(ds, Path(a.processed), Path(a.results), a.hp_from, a.check)


if __name__ == "__main__":
    sys.exit(main())
