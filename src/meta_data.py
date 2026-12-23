"""
meta_data.py
============
The ONLY entry point through which phase-3 code reads base predictions.

* Reads processed/<ds>/phase2/<MFS|MSF>/preds_*.parquet (dev files only).  In phase "dev" it
  refuses any file or row that is not val-A / val-B / C-hold dev (leakage check L8).
* Builds the seven legacy meta-features (combiners.raw_features).  Strata, raw/protocol cold flags,
  C-nat, fallback modes and the degenerate flag are attached as ANALYSIS columns only; they are
  never part of the feature matrix (L14).
* Evaluation targets (identical row sets for both model sets, checked by the caller):
    E_B        every val-B row of SFK (strata 0-2)
    E_C_k{k}   C-hold aligned dev targets (ts > t_k) for reveal size k, cold users + cold items
  C-hold subgroup labels are protocol independent:
    cold_user, cold_item_warmuser (the user has raw history at t_k), cold_item_joint (it has none).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from combiners import FEATS, MODELS, raw_features

KS = (1, 3, 5)
ANALYSIS_COLS = ["stratum", "protocol_cold_u", "protocol_cold_i", "raw_cold_u", "raw_cold_i",
                 "cnat_u", "cnat_i", "p1_mode", "p2_mode", "p4_mode", "degenerate", "subgroup"]


class MetaData:
    def __init__(self, processed, dataset, model_set, phase="dev"):
        if phase != "dev":
            raise ValueError("only phase='dev' is implemented; test files are locked")
        self.dataset, self.model_set, self.phase = dataset, model_set, phase
        base = Path(processed) / dataset
        d = base / "phase2" / model_set
        with open(base / "raw" / "boundaries.json", encoding="utf-8") as f:
            self.t_k = int(json.load(f)["boundaries"]["t_val"])
        with open(d / "provenance.json", encoding="utf-8") as f:
            self.provenance = json.load(f)

        val = pd.read_parquet(d / "preds_val.parquet")
        if not set(val["window"].unique()) <= {"valA", "valB"}:
            raise RuntimeError("L8: a non-validation window appeared in preds_val")
        val["subgroup"] = "val"
        self.val = val.reset_index(drop=True)

        raw = pd.read_parquet(base / "raw" / "raw_clean.parquet", columns=["user", "ts"])
        users_with_history = np.unique(raw.loc[raw["ts"] <= self.t_k, "user"].to_numpy())

        self.cold = {}
        for k in KS:
            fu, fi = d / f"preds_cold_user_dev_k{k}.parquet", d / f"preds_cold_item_dev_k{k}.parquet"
            cu, ci = pd.read_parquet(fu), pd.read_parquet(fi)
            cu["subgroup"] = "cold_user"
            ci["subgroup"] = np.where(np.isin(ci["user"].to_numpy(), users_with_history),
                                      "cold_item_warmuser", "cold_item_joint")
            both = pd.concat([cu, ci], ignore_index=True)
            both = both[both["aligned"].to_numpy()].reset_index(drop=True)
            for c in ("stratum",):
                both[c] = -1
            for c in ("protocol_cold_u", "protocol_cold_i", "raw_cold_u", "raw_cold_i", "cnat_u", "cnat_i"):
                if c not in both:
                    both[c] = False
            self.cold[k] = both

    # ------------------------------------------------------------------
    def meta_train(self, strata):
        v = self.val
        return v[(v["window"] == "valA") & v["stratum"].isin(list(strata))].reset_index(drop=True)

    def targets(self):
        out = {"E_B": self.val[self.val["window"] == "valB"].reset_index(drop=True)}
        for k in KS:
            out[f"E_C_k{k}"] = self.cold[k]
        return out

    @staticmethod
    def features(df):
        X = raw_features(df)
        assert X.shape[1] == len(FEATS), "L14: feature matrix must hold exactly the legacy features"
        return X

    @staticmethod
    def arrays(df):
        return dict(X=MetaData.features(df), P=df[MODELS].to_numpy(float), y=df["rating"].to_numpy(float),
                    n_u=df["n_u"].to_numpy(float), n_i=df["n_i"].to_numpy(float),
                    users=df["user"].to_numpy(), row_id=df["row_id"].to_numpy())


# ----------------------------------------------------------------------
# analysis groups (never used as features)
# ----------------------------------------------------------------------
def groups(df, target):
    """Boolean masks of the reporting groups for one evaluation target."""
    g = {"all": np.ones(len(df), dtype=bool)}
    if target == "E_B":
        for s in (0, 1, 2):
            g[f"stratum{s}"] = (df["stratum"] == s).to_numpy()
        pc = (df["protocol_cold_u"] | df["protocol_cold_i"]).to_numpy()
        g["protocol_cold"] = pc
        g["raw_cold_user"] = df["raw_cold_u"].to_numpy()
        g["protocol_only_cold_user"] = (df["protocol_cold_u"] & ~df["raw_cold_u"]).to_numpy()
        g["cnat_user"] = df["cnat_u"].to_numpy()
        g["n_u=0"] = (df["n_u"] == 0).to_numpy()
    else:
        for sg in ("cold_user", "cold_item_warmuser", "cold_item_joint"):
            g[sg] = (df["subgroup"] == sg).to_numpy()
    g["degenerate"] = df["degenerate"].to_numpy()
    for m in sorted(df["p1_mode"].unique()):
        g[f"mode={m}"] = (df["p1_mode"] == m).to_numpy()
        if target == "E_B":
            for s in (0, 1, 2):
                mk = g[f"mode={m}"] & g[f"stratum{s}"]
                if mk.any():
                    g[f"mode={m}&stratum{s}"] = mk
    return {k: v for k, v in g.items() if v.any()}
