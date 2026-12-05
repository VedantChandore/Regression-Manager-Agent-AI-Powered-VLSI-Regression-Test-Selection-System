"""
LLM-callable tools for the v2 engine. Each returns a JSON-serialisable dict with `success`.
They are registered into src/tools.py so the existing chat agent can call them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from .cli import DEFAULT_DB

_DB_ENV = "REGRESSION_DB"


def _db_path() -> str:
    return os.getenv(_DB_ENV, DEFAULT_DB)


def _open(auto_generate: bool = True):
    from .store import RegressionDB
    path = _db_path()
    generated = False
    if not Path(path).exists():
        if not auto_generate:
            raise FileNotFoundError(f"{path} missing; call generate_regression_history first")
        from .generate import generate
        generate(path)
        generated = True
    return RegressionDB(path), generated


def _wrap(fn):
    def inner(*a, **kw):
        try:
            out = fn(*a, **kw)
            out.setdefault("success", True)
            return out
        except Exception as e:
            return {"success": False, "error": f"{type(e).__name__}: {e}"}
    inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
    import inspect
    inner.__signature__ = inspect.signature(fn)
    return inner


@_wrap
def generate_regression_history(n_commits: int = 120, seed: int = 7) -> dict:
    """(Re)build the regression history DB: commits, full nightly runs, coverage."""
    from .generate import generate
    return {"db": _db_path(), **generate(_db_path(), int(n_commits), int(seed))}


@_wrap
def regression_overview(last_n: int = 10) -> dict:
    """Project status: blocks, tests, recent commits with pass/fail counts."""
    db, gen = _open()
    runs, commits = db.runs(), db.commits()
    per = runs.groupby("commit_idx").status.value_counts().unstack(fill_value=0)
    recent = []
    for _, c in commits.tail(int(last_n)).iterrows():
        row = per.loc[c["idx"]] if c["idx"] in per.index else {}
        recent.append({"idx": int(c["idx"]), "sha": c["sha"][:8], "author": c["author"], "message": c["message"],
                       "touched": c["touched"], "fail": int(row.get("FAIL", 0)), "error": int(row.get("ERROR", 0)),
                       "pass": int(row.get("PASS", 0))})
    tests = db.tests()
    head = runs[runs.commit_idx == runs.commit_idx.max()]
    return {"db": _db_path(), "generated_now": gen, "n_commits": len(commits), "n_tests": len(tests),
            "n_candidates": int(sum(len(s) for s in tests.seeds)),
            "full_regression_runtime_s": round(float(head.runtime_s.sum()), 1),
            "blocks": sorted({m for ms in tests.modules for m in ms}),
            "failing_at_head": sorted(head.loc[head.status == "FAIL", "key"]),
            "recent_commits": recent}


@_wrap
def plan_regression_run(budget: float = 0.2, commit_idx: Optional[int] = None,
                           touched_blocks: Optional[List[str]] = None, lines_changed: int = 50,
                           risk_weight: float = 0.6, model: str = "logreg") -> dict:
    """Plan a selective regression: which (test, seed) runs to launch, in order, within budget."""
    from .engine import plan_regression
    db, gen = _open()
    r = plan_regression(db, commit_idx, touched_blocks, int(lines_changed), float(budget),
                        float(risk_weight), model)
    r["missed_bins"] = r["missed_bins"][:25]
    r["generated_now"] = gen
    return r


@_wrap
def evaluate_selection(budget: float = 0.2, model: str = "logreg") -> dict:
    """Walk-forward replay of the selector vs baselines (random, coverage-only, history-only, full)."""
    from .evaluate import evaluate
    db, gen = _open()
    r = evaluate(db, budget=float(budget), model=model)
    return {"budget": r["budget"], "model": model, "commits_evaluated": r["commits_evaluated"],
            "commits_with_failures": r["commits_with_failures"],
            "commits_with_new_bugs": r["commits_with_new_bugs"],
            "summary": r["summary"].reset_index().to_dict(orient="records"),
            "metric_notes": {"new_bug_detect": "bugs introduced by the commit that the selection caught",
                             "bug_recall": "distinct failing root causes caught",
                             "fail_recall": "failing runs selected",
                             "apfd": "how early failures surface in the launch order (1 = best)"}}


@_wrap
def triage_failures(commit_idx: Optional[int] = None) -> dict:
    """Bucket a commit's failures by signature: NEW / RECURRING / known / infra, with suspect commits."""
    from .engine import triage
    db, _ = _open()
    return triage(db, commit_idx)


@_wrap
def find_coverage_holes(commit_idx: Optional[int] = None) -> dict:
    """Covergroup bins never hit (whole history or one commit)."""
    from .engine import coverage_holes
    db, _ = _open()
    return coverage_holes(db, commit_idx)


def _fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


_INT = {"type": "integer"}
V2_TOOL_DEFINITIONS = [
    _fn("regression_overview",
        "v2 engine: overview of the regression database (commits, blocks, tests, recent pass/fail). "
        "Call first when the user asks about project/regression status or history.",
        {"last_n": {**_INT, "description": "recent commits to list (default 10)"}}),
    _fn("plan_regression_run",
        "v2 engine: plan a change-aware, risk-based selective regression. Trains a failure-risk model on "
        "past commits, then solves an ILP maximising coverage + predicted failures within a runtime budget. "
        "Use for 'what should I run for this commit/change', CI/nightly planning, or 'block X changed'.",
        {"budget": {"type": "number", "description": "fraction of full-regression runtime, e.g. 0.2"},
         "commit_idx": {**_INT, "description": "replay an existing commit (default latest)"},
         "touched_blocks": {"type": "array", "items": {"type": "string"},
                            "description": "plan for a NEW commit touching these blocks: "
                                           "jk_ff, t_ff, counter, comparator, subtractor"},
         "lines_changed": _INT,
         "risk_weight": {"type": "number", "description": "0 = coverage only, 1 = risk only (default 0.6)"},
         "model": {"type": "string", "enum": ["logreg", "gbt", "heuristic"]}}),
    _fn("evaluate_selection",
        "v2 engine: walk-forward evaluation of the selector against baselines on the history "
        "(bug detection, escapes, coverage retained, runtime, APFD). Use when asked how good/accurate it is.",
        {"budget": {"type": "number"}, "model": {"type": "string", "enum": ["logreg", "gbt", "heuristic"]}}),
    _fn("triage_failures",
        "v2 engine: triage a commit's failures into signature buckets (NEW / RECURRING / known / infra) "
        "with suspect commits since the tests last passed.",
        {"commit_idx": _INT}),
    _fn("find_coverage_holes",
        "v2 engine: functional coverage holes per covergroup item, for the whole history or one commit.",
        {"commit_idx": _INT}),
    _fn("generate_regression_history",
        "v2 engine: regenerate the simulated project history (destroys the existing DB). Only when asked.",
        {"n_commits": _INT, "seed": _INT}),
]

V2_TOOL_FUNCTIONS = {
    "regression_overview": regression_overview,
    "plan_regression_run": plan_regression_run,
    "evaluate_selection": evaluate_selection,
    "triage_failures": triage_failures,
    "find_coverage_holes": find_coverage_holes,
    "generate_regression_history": generate_regression_history,
}
