"""
High-level operations used by the CLI and the agent tools.

    plan_regression   train on history, score every (test, seed) for a commit, solve the
                      budgeted selection, return the launch list with reasons
    triage            bucket failures of a commit, separate infra noise, mark new vs known,
                      list suspect commits since each test last passed
    coverage_holes    bins never hit (whole history, or a commit's runs, or a selection)
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .duts import DUTS
from .risk import RiskModel, build_features
from .select import select
from .store import RegressionDB


def plan_regression(db: RegressionDB, commit_idx: Optional[int] = None, touched: Optional[List[str]] = None,
                    lines_changed: int = 50, budget: float = 0.2, risk_weight: float = 0.6,
                    model: str = "logreg", rerun_failures: bool = True, top_reasons: int = 3) -> dict:
    """Plan the run for an existing commit (`commit_idx`, replay) or for a new commit
    described by `touched` blocks (not yet in the DB)."""
    pending = None
    if touched is not None:
        unknown = sorted(set(touched) - set(DUTS))
        if unknown:
            raise ValueError(f"unknown blocks {unknown}; known: {sorted(DUTS)}")
        pending = {"touched": touched, "lines_changed": lines_changed}
    feats = build_features(db, pending)
    if pending is not None:
        commit_idx = int(feats["commit_idx"].max())
        info = {"idx": commit_idx, "touched": touched, "message": "(pending commit)", "lines_changed": lines_changed}
    else:
        commit_idx = db.last_commit_idx() if commit_idx is None else int(commit_idx)
        c = db.commits().set_index("idx").loc[commit_idx]
        info = {"idx": commit_idx, "touched": c["touched"], "message": c["message"],
                "lines_changed": int(c["lines_changed"]), "sha": c["sha"]}

    hist, cur = feats[feats.commit_idx < commit_idx], feats[feats.commit_idx == commit_idx].copy()
    if cur.empty:
        raise ValueError(f"no candidates for commit {commit_idx}")
    rm = RiskModel(model).fit(hist)
    cur["risk"] = rm.predict(cur)
    must = list(cur.loc[cur.failed_prev == 1, "key"]) if rerun_failures else []
    sel = select(cur, budget, info["touched"], risk_weight=risk_weight, must_run=must)

    by_key = cur.set_index("key")
    launch = []
    for rank, k in enumerate(sel.keys, 1):
        r = by_key.loc[k]
        launch.append({"rank": rank, "run": k, "risk": round(float(r["risk"]), 3),
                       "exp_runtime_s": round(float(r["exp_runtime"]), 1),
                       "blocks": list(r["modules"]),
                       "why": rm.explain(r, top_reasons) + (["must-run: failed last commit"] if k in sel.must_run else [])})
    skipped = by_key.drop(index=sel.keys).sort_values("risk", ascending=False)
    return {
        "commit": info,
        "model": {"kind": rm.fitted_kind, "trained_on_runs": rm.n_train, "positives": rm.n_pos,
                  "coefficients": {k: round(v, 3) for k, v in rm.coefficients().items()}},
        "selection": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sel.as_dict().items()
                      if k not in ("keys", "missed_bins")},
        "missed_bins": sel.missed_bins,
        "launch_order": launch,
        "highest_risk_skipped": [{"run": k, "risk": round(float(r["risk"]), 3),
                                  "exp_runtime_s": round(float(r["exp_runtime"]), 1)}
                                 for k, r in skipped.head(5).iterrows()],
    }


# ── triage ──────────────────────────────────────────────────────────────────

_NUM = re.compile(r"@ \d+ns|\b\d+ns\b|retry \d+|farm\d+|\b\d{4,}\b")
_INFRA = re.compile(r"license|killed by signal|PH_TIMEOUT|memory limit", re.I)


def normalise_signature(sig: str) -> str:
    """Strip times/ids; in the stimulus snapshot keep control bits (0/1), mask data values."""
    sig = _NUM.sub("<N>", sig or "")
    return re.sub(r"=(\d+)", lambda m: "=" + (m.group(1) if m.group(1) in ("0", "1") else "N"), sig).strip()


def triage(db: RegressionDB, commit_idx: Optional[int] = None) -> dict:
    commit_idx = db.last_commit_idx() if commit_idx is None else int(commit_idx)
    runs = db.runs(upto=commit_idx + 1)
    cur = runs[runs.commit_idx == commit_idx]
    bad = cur[cur.status != "PASS"].copy()
    commits = db.commits().set_index("idx")
    prev = runs[runs.commit_idx < commit_idx]
    prev_sigs = set(prev.loc[prev.status == "FAIL", "signature"].map(normalise_signature))
    last = prev[prev.commit_idx == commit_idx - 1]
    last_sigs = set(last.loc[last.status == "FAIL", "signature"].map(normalise_signature))

    buckets: Dict[str, dict] = {}
    for _, r in bad.iterrows():
        norm = normalise_signature(r["signature"])
        b = buckets.setdefault(norm, {"signature": norm, "kind": "infra" if _INFRA.search(r["signature"]) else "rtl",
                                      "runs": [], "tests": set(), "example": r["signature"]})
        b["runs"].append(r["key"])
        b["tests"].add(r["test"])

    out = []
    for b in buckets.values():
        b["count"], b["tests"] = len(b["runs"]), sorted(b["tests"])
        if b["kind"] == "rtl":
            # known: still failing from the last commit; recurring: seen before, had gone away
            b["status"] = ("known" if b["signature"] in last_sigs
                           else "RECURRING" if b["signature"] in prev_sigs else "NEW")
            # suspect window: commits since these runs last passed that touched their blocks
            last_pass = prev[(prev.key.isin(b["runs"])) & (prev.status == "PASS")]["commit_idx"]
            start = int(last_pass.max()) + 1 if len(last_pass) else 0
            blocks = {m for t in b["tests"] for m in db.tests().set_index("name").at[t, "modules"]}
            sus = commits.loc[start:commit_idx]
            sus = sus[sus.touched.map(lambda ts: bool(set(ts) & blocks))]
            b["suspect_commits"] = [{"idx": int(i), "sha": c["sha"], "author": c["author"], "message": c["message"]}
                                    for i, c in sus.tail(5).iterrows()]
        else:
            b["status"] = "infra – rerun"
        out.append(b)
    rank = {"NEW": 0, "RECURRING": 1, "known": 2}
    out.sort(key=lambda b: (b["kind"] != "rtl", rank.get(b["status"], 3), -b["count"]))
    return {"commit": commit_idx, "runs": int(len(cur)), "failing": int((cur.status == "FAIL").sum()),
            "infra_errors": int((cur.status == "ERROR").sum()), "buckets": out}


# ── coverage holes ──────────────────────────────────────────────────────────

def coverage_holes(db: RegressionDB, commit_idx: Optional[int] = None,
                   keys: Optional[Iterable[str]] = None) -> dict:
    """Bins of the covergroup universe not hit by: all history (default), one commit's runs,
    or a subset of that commit's runs (`keys`, e.g. a selection)."""
    universe = set(db.bins()["name"])
    runs = db.runs() if commit_idx is None else db.runs(commit_idx=int(commit_idx))
    if keys is not None:
        runs = runs[runs.key.isin(set(keys))]
    hit = set().union(*db.run_bins(runs["id"]).values()) if len(runs) else set()
    holes = sorted(universe - hit)
    by_item = defaultdict(list)
    for h in holes:
        mod, cg, rest = h.split(".", 2)
        item, b = rest.split("[", 1)
        by_item[f"{mod}.{cg}.{item}"].append(b.rstrip("]"))
    return {"scope": "history" if commit_idx is None else f"commit {commit_idx}" + (" (subset)" if keys else ""),
            "universe": len(universe), "hit": len(universe & hit),
            "coverage_pct": round(100 * len(universe & hit) / len(universe), 2) if universe else 0.0,
            "holes": dict(by_item)}
