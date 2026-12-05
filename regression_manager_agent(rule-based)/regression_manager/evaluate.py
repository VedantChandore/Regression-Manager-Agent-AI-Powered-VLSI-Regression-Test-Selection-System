"""
Walk-forward evaluation: replay history as if each commit had run only the selected subset.

For every commit c after a warm-up, the model is trained on commits < c, the selection is
made with no knowledge of c's results, and is then scored against the full regression that
actually ran at c:

    bug_recall         distinct failing root causes with ≥1 failing run selected / all failing
    new_bug_detect     bugs introduced *in this commit* that were caught (the escape metric)
    fail_recall        failing runs selected / failing runs
    commit_detect      commit had a failure and the selection caught at least one
    coverage_retained  bins hit by selected runs / bins hit by the full regression
    runtime_pct        actual runtime of selected runs / full regression
    apfd               Average Percentage of Faults Detected of the launch order

Baselines: random (avg of 5 draws), coverage_only (v1-style: max coverage, no risk/change info),
history_only (rank by past failures), full (everything).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .risk import RiskModel, build_features
from .select import select
from .store import RegressionDB

STRATEGIES = ("regression_manager", "coverage_only", "history_only", "random", "full")


def _fill(order: List[str], t: Dict[str, float], B: float) -> List[str]:
    out, acc = [], 0.0
    for k in order:
        if acc + t[k] <= B:
            out.append(k)
            acc += t[k]
    return out


def _apfd(order: List[str], fails: Dict[str, str], n_total: int) -> Optional[float]:
    faults = set(fails.values())
    if not faults:
        return None
    pos = {}
    for i, k in enumerate(order, 1):
        f = fails.get(k)
        if f and f not in pos:
            pos[f] = i
    n, m = n_total, len(faults)
    tf = sum(pos.get(f, n + 1) for f in faults)   # undetected faults count as after the end
    return 1 - tf / (n * m) + 1 / (2 * n)


def evaluate(db: RegressionDB, budget: float = 0.2, warmup: int = 20, retrain_every: int = 5,
             model: str = "logreg", risk_weight: float = 0.6, strategies=STRATEGIES,
             feats: Optional[pd.DataFrame] = None, progress=None) -> dict:
    """`progress`: optional wrapper over the commit sequence (e.g. regression_manager.ui.progress)."""
    feats = build_features(db) if feats is None else feats
    truth = db.runs(truth=True)
    truth["bins"] = truth["id"].map(db.run_bins(truth["id"]))
    commits = db.commits().set_index("idx")
    introduced = db.bug_truth().query("event == 'introduced'").groupby("commit_idx")["bug_id"].apply(set)

    rm: Optional[RiskModel] = None
    rows = []
    todo = [i for i in sorted(feats.commit_idx.unique()) if i >= warmup]
    for idx in (progress(todo) if progress else todo):
        if rm is None or (idx - warmup) % retrain_every == 0:
            rm = RiskModel(model).fit(feats[feats.commit_idx < idx])
        cur = feats[feats.commit_idx == idx].copy()
        cur["risk"] = rm.predict(cur)
        tr = truth[truth.commit_idx == idx].set_index("key")
        fails = tr.loc[tr.status == "FAIL", "root_cause"].to_dict()
        full_bins = set().union(*tr["bins"])
        full_rt = tr["runtime_s"].sum()
        t_exp = dict(zip(cur.key, cur.exp_runtime))
        B = budget * sum(t_exp.values())
        touched = commits.at[idx, "touched"]
        new_bugs = {b for b in introduced.get(idx, set()) if b in set(fails.values())}

        orders: Dict[str, List[List[str]]] = {}
        for s in strategies:
            if s == "regression_manager":
                must = list(cur.loc[cur.failed_prev == 1, "key"])
                orders[s] = [select(cur, budget, touched, risk_weight=risk_weight, must_run=must).keys]
            elif s == "coverage_only":
                orders[s] = [select(cur.assign(risk=0.0), budget, (), risk_weight=0.0).keys]
            elif s == "history_only":
                o = cur.sort_values(["ewm_fail", "failed_prev"], ascending=False).key.tolist()
                orders[s] = [_fill(o, t_exp, B)]
            elif s == "random":
                orders[s] = []
                for r in range(5):
                    o = cur.key.tolist()
                    random.Random(f"{idx}:{r}").shuffle(o)
                    orders[s].append(_fill(o, t_exp, B))
            elif s == "full":
                orders[s] = [cur.sort_values("risk", ascending=False).key.tolist()]

        for s, draws in orders.items():
            ms = []
            for sel in draws:
                ss = set(sel)
                caught = {fails[k] for k in ss if k in fails}
                rest = [k for k in cur.sort_values("risk", ascending=False).key if k not in ss]
                ms.append(dict(
                    bug_recall=len(caught) / len(set(fails.values())) if fails else np.nan,
                    new_bug_detect=len(new_bugs & caught) / len(new_bugs) if new_bugs else np.nan,
                    fail_recall=len(ss & set(fails)) / len(fails) if fails else np.nan,
                    commit_detect=float(bool(caught)) if fails else np.nan,
                    coverage_retained=len(set().union(*tr.loc[list(ss & set(tr.index)), "bins"]) & full_bins)
                    / len(full_bins) if full_bins else np.nan,
                    runtime_pct=100 * tr.loc[list(ss & set(tr.index)), "runtime_s"].sum() / full_rt,
                    apfd=_apfd(sel + rest, fails, len(cur)),
                    n_selected=len(sel),
                ))
            rows.append(dict(commit_idx=idx, strategy=s, n_new_bugs=len(new_bugs), n_fails=len(fails),
                             **pd.DataFrame(ms).mean(numeric_only=True).to_dict()))

    per = pd.DataFrame(rows)
    metrics = ["new_bug_detect", "bug_recall", "fail_recall", "commit_detect", "coverage_retained",
               "runtime_pct", "apfd", "n_selected"]
    summary = per.groupby("strategy")[metrics].mean().reindex([s for s in strategies]).round(3)
    return {
        "budget": budget, "warmup": warmup, "model": model,
        "commits_evaluated": int(per.commit_idx.nunique()),
        "commits_with_failures": int((per[per.strategy == strategies[0]].n_fails > 0).sum()),
        "commits_with_new_bugs": int((per[per.strategy == strategies[0]].n_new_bugs > 0).sum()),
        "summary": summary,
        "per_commit": per,
    }
