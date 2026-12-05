"""
Failure-risk model: P(run fails at commit c) from information available *before* running c.

Features for candidate i = (test, seed) at commit c use only commits < c, plus the metadata of
commit c itself (which blocks it touched, how big the change is) — exactly what a CI system
knows when it must decide what to launch.

    ewm_fail         exponentially weighted fail history of this run
    failed_prev      failed at the previous commit (known, unfixed failure)
    since_fail       commits since last failure (scaled, 1 = never failed)
    flaky_rate       share of infra ERRORs (not RTL failures)
    cov_overlap      share of the run's coverage bins inside blocks touched by commit c
    touch_affinity   how often this run failed when its blocks were touched before
    change_size      log lines changed, only when the change touches the run's blocks
    runtime_norm     cost of the run relative to the most expensive one
    is_random        constrained-random (vs directed)
    breadth          bins hit by this run / largest bin count (how much it exercises)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .coverage import bin_module
from .store import RegressionDB

FEATURES = ["ewm_fail", "failed_prev", "since_fail", "flaky_rate", "cov_overlap", "touch_affinity",
            "change_size", "runtime_norm", "is_random", "breadth"]
EWM_ALPHA = 0.3


def _feature_row(idx, key, s, mods, kind, touched, lines, max_rt, max_bins) -> dict:
    bins = s["bins"]
    hits_mod = bool(mods & touched)
    if bins:
        overlap = sum(bin_module(b) in touched for b in bins) / len(bins)
    else:
        overlap = len(mods & touched) / len(mods)
    return dict(
        commit_idx=idx, key=key, test=s["test"], seed=s["seed"],
        ewm_fail=s["ewm"],
        failed_prev=float(s["last_status"] == "FAIL"),
        since_fail=1.0 if s["last_fail"] is None else min(idx - s["last_fail"], 30) / 30,
        flaky_rate=s["n_err"] / (s["n"] + 1),
        cov_overlap=overlap,
        touch_affinity=(s["touch_fail"] + 0.1) / (s["touch_n"] + 1) if hits_mod else 0.0,
        change_size=math.log1p(lines) / 8 if hits_mod else 0.0,
        runtime_norm=s["runtime"] / max_rt,
        is_random=float(kind == "random"),
        breadth=len(bins) / max_bins,
        exp_runtime=s["runtime"],
        bins=bins,
        modules=tuple(sorted(mods)),
    )


def build_features(db: RegressionDB, pending: Optional[dict] = None) -> pd.DataFrame:
    """One row per (commit, candidate): features from history before that commit, plus the
    observed status at that commit as `label` (1 FAIL, 0 PASS, NaN for infra ERROR).

    `pending={"touched": [...], "lines_changed": n}` appends rows for a commit that has not
    been run yet (commit_idx = last + 1, label NaN) — the input to planning a CI run."""
    commits = db.commits().set_index("idx")
    tests = db.tests().set_index("name")
    runs = db.runs()
    runs["bins"] = runs["id"].map(db.run_bins(runs["id"]))
    by_commit = {i: g.set_index("key") for i, g in runs.groupby("commit_idx")}

    st: Dict[str, dict] = {}
    rows: List[dict] = []
    max_bins = 1

    def state(key, test, seed, runtime):
        return st.setdefault(key, dict(ewm=0.0, last_fail=None, n=0, n_err=0, touch_n=0, touch_fail=0,
                                       last_status=None, runtime=runtime, bins=frozenset(),
                                       test=test, seed=int(seed)))

    for idx in commits.index:
        cur = by_commit.get(idx)
        if cur is None:
            continue
        touched = set(commits.at[idx, "touched"])
        lines = commits.at[idx, "lines_changed"]
        max_rt = max((s["runtime"] for s in st.values()), default=1.0) or 1.0
        for key, r in cur.iterrows():
            s = state(key, r["test"], r["seed"], r["runtime_s"])
            mods = set(tests.at[r["test"], "modules"])
            row = _feature_row(idx, key, s, mods, tests.at[r["test"], "kind"], touched, lines, max_rt, max_bins)
            row["label"] = np.nan if r["status"] == "ERROR" else float(r["status"] == "FAIL")
            row["status"] = r["status"]
            rows.append(row)
            # ── update state with the observed outcome at idx ──
            failed = r["status"] == "FAIL"
            s["n"] += 1
            if r["status"] == "ERROR":
                s["n_err"] += 1
            else:
                s["ewm"] = EWM_ALPHA * failed + (1 - EWM_ALPHA) * s["ewm"]
                s["last_status"] = r["status"]
                if failed:
                    s["last_fail"] = idx
                if mods & touched:
                    s["touch_n"] += 1
                    s["touch_fail"] += failed
                if r["bins"]:
                    s["bins"] = r["bins"]
                    max_bins = max(max_bins, len(r["bins"]))
            s["runtime"] = 0.7 * s["runtime"] + 0.3 * r["runtime_s"]

    if pending is not None:
        idx = (int(commits.index.max()) + 1) if len(commits) else 0
        touched = set(pending.get("touched", []))
        lines = int(pending.get("lines_changed", 50))
        max_rt = max((s["runtime"] for s in st.values()), default=1.0) or 1.0
        for name, t in tests.iterrows():
            for seed in t["seeds"]:
                key = f"{name}:{seed}"
                s = state(key, name, seed, 60.0)
                row = _feature_row(idx, key, s, set(t["modules"]), t["kind"], touched, lines, max_rt, max_bins)
                row["label"], row["status"] = np.nan, None
                rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class RiskModel:
    kind: str = "logreg"            # logreg | gbt | heuristic
    model: object = None
    fitted_kind: str = "heuristic"
    n_train: int = 0
    n_pos: int = 0

    def fit(self, feats: pd.DataFrame) -> "RiskModel":
        d = feats.dropna(subset=["label"])
        self.n_train, self.n_pos = len(d), int(d["label"].sum())
        if self.kind == "heuristic" or self.n_pos < 5 or self.n_pos == len(d):
            self.fitted_kind = "heuristic"
            return self
        X, y = d[FEATURES].to_numpy(float), d["label"].to_numpy(int)
        if self.kind == "gbt":
            from sklearn.ensemble import HistGradientBoostingClassifier
            self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                                        class_weight="balanced", random_state=0)
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            self.model = make_pipeline(StandardScaler(),
                                       LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=1000))
        self.model.fit(X, y)
        self.fitted_kind = self.kind
        return self

    @staticmethod
    def heuristic(f: pd.DataFrame) -> np.ndarray:
        s = (0.55 * f["failed_prev"] + 0.2 * f["ewm_fail"]
             + 0.35 * f["cov_overlap"] * (0.4 + f["touch_affinity"]) + 0.05 * f["is_random"])
        return np.clip(s.to_numpy(float), 0.0, 1.0)

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        if self.fitted_kind == "heuristic" or self.model is None:
            return self.heuristic(feats)
        return self.model.predict_proba(feats[FEATURES].to_numpy(float))[:, 1]

    def explain(self, row: pd.Series, top: int = 3) -> List[str]:
        """Human-readable reasons: features that are present for this run and push its risk up."""
        if self.fitted_kind == "logreg":
            scaler, lr = self.model[0], self.model[-1]
            z = (row[FEATURES].to_numpy(float) - scaler.mean_) / scaler.scale_
            contrib = dict(zip(FEATURES, z * lr.coef_[0]))
        else:
            contrib = {"failed_prev": 0.55 * row["failed_prev"], "ewm_fail": 0.2 * row["ewm_fail"],
                       "cov_overlap": 0.35 * row["cov_overlap"], "is_random": 0.05 * row["is_random"]}
        reasons = []
        for f, v in sorted(contrib.items(), key=lambda kv: -kv[1]):
            text = _reason(f, float(row[f]))
            if v > 0.05 and text:
                reasons.append(text)
            if len(reasons) == top:
                break
        return reasons

    def coefficients(self) -> Dict[str, float]:
        if self.fitted_kind != "logreg":
            return {}
        return dict(zip(FEATURES, map(float, self.model[-1].coef_[0])))


def _reason(f: str, x: float) -> Optional[str]:
    if f == "failed_prev" and x:
        return "failed at the previous commit"
    if f == "ewm_fail" and x > 0.01:
        return f"recent fail rate {x:.0%}"
    if f == "since_fail" and x < 1:
        return f"last failed {round(x * 30)} commit(s) ago"
    if f == "cov_overlap" and x > 0:
        return f"{x:.0%} of its coverage is in changed blocks"
    if f == "touch_affinity" and x > 0.15:
        return f"failed {x:.0%} of the time its blocks changed"
    if f == "change_size" and x > 0:
        return f"~{round(math.expm1(x * 8))}-line change to its blocks"
    if f == "is_random" and x:
        return "constrained-random stimulus"
    if f == "breadth" and x > 0.5:
        return "broad functional coverage"
    return None
