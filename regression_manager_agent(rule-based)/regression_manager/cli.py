"""Command-line entry point: python -m regression_manager <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DB = str(Path(__file__).resolve().parents[1] / "output" / "regression_manager" / "regression.db")
TAGLINE = "change-aware  ·  risk-driven  ·  coverage-closed   regression manager for digital design verification"


def _db(path):
    from .store import RegressionDB
    if not Path(path).exists():
        sys.exit(f"{path} does not exist; run `python -m regression_manager generate --db {path}` first")
    return RegressionDB(path)


def _banner(db_path: str, extra=()):
    from . import ui
    info = [ui.paint("db ", ui.GREY) + ui.paint(Path(db_path).name, ui.WHITE)] + list(extra)
    ui.emit(ui.banner(TAGLINE, info))


def _evaluate_all(db, budgets, model, warmup):
    from . import ui
    from .evaluate import evaluate
    from .risk import build_features
    with _status("building risk features from history"):
        feats = build_features(db)
    out = []
    for b in budgets:
        out.append(evaluate(db, budget=b, warmup=warmup, model=model, feats=feats,
                            progress=lambda xs, b=b: ui.progress(xs, f"replaying @ {b:.0%} budget", ui.GREEN)))
    return out


class _status:
    """One-line spinner-less status for short phases (stderr, TTY only)."""
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        from . import ui
        if sys.stderr.isatty():
            sys.stderr.write(f"\r  {ui.paint('…', ui.CYAN)} {ui.paint(self.msg, ui.GREY)}")
            sys.stderr.flush()

    def __exit__(self, *a):
        from . import ui
        if sys.stderr.isatty():
            sys.stderr.write(f"\r  {ui.paint('✔', ui.GREEN)} {ui.paint(self.msg, ui.GREY)}\n")
            sys.stderr.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="regression_manager", description="Change-aware, risk-based regression manager")
    ap.add_argument("--no-color", action="store_true", help="plain text output")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("guide", help="how to use Regression Manager, step by step")

    d = sub.add_parser("dashboard", help="full tour: health, blocks, plan, triage, holes, evaluation")
    d.add_argument("--db", default=DEFAULT_DB)
    d.add_argument("--touched", nargs="+", help="plan for a NEW commit touching these blocks")
    d.add_argument("--commit", type=int, help="plan/triage an existing commit (default: latest)")
    d.add_argument("--lines", type=int, default=80)
    d.add_argument("--budget", type=float, default=0.2)
    d.add_argument("--eval-budget", type=float, nargs="+", default=[0.2])
    d.add_argument("--no-eval", action="store_true", help="skip the walk-forward evaluation")
    d.add_argument("--top", type=int, default=14)

    g = sub.add_parser("generate", help="simulate a project history and its nightly regressions")
    g.add_argument("--db", default=DEFAULT_DB)
    g.add_argument("--commits", type=int, default=120)
    g.add_argument("--seed", type=int, default=7)

    s = sub.add_parser("select", help="plan a selective regression for a commit")
    s.add_argument("--db", default=DEFAULT_DB)
    s.add_argument("--commit", type=int, help="replay an existing commit (default: latest)")
    s.add_argument("--touched", nargs="+", help="plan for a NEW commit touching these blocks")
    s.add_argument("--lines", type=int, default=50)
    s.add_argument("--budget", type=float, default=0.2, help="fraction of full-regression runtime")
    s.add_argument("--risk-weight", type=float, default=0.6)
    s.add_argument("--model", choices=["logreg", "gbt", "heuristic"], default="logreg")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--json", action="store_true")

    e = sub.add_parser("evaluate", help="walk-forward replay against baselines")
    e.add_argument("--db", default=DEFAULT_DB)
    e.add_argument("--budget", type=float, nargs="+", default=[0.1, 0.2, 0.35])
    e.add_argument("--model", choices=["logreg", "gbt", "heuristic"], default="logreg")
    e.add_argument("--warmup", type=int, default=20)
    e.add_argument("--csv", help="write per-commit metrics here")

    t = sub.add_parser("triage", help="bucket the failures of a commit")
    t.add_argument("--db", default=DEFAULT_DB)
    t.add_argument("--commit", type=int)

    h = sub.add_parser("holes", help="coverage holes")
    h.add_argument("--db", default=DEFAULT_DB)
    h.add_argument("--commit", type=int)

    o = sub.add_parser("status", help="project health and per-block view")
    o.add_argument("--db", default=DEFAULT_DB)

    i = sub.add_parser("ingest", help="import a legacy CSV")
    i.add_argument("csv")
    i.add_argument("--db", default=str(Path(DEFAULT_DB).with_name("legacy.db")))

    a = ap.parse_args(argv)
    from . import ui, views
    if a.no_color:
        ui.configure(False)
    pd.set_option("display.width", 200)

    if a.cmd in (None, "guide"):
        ui.emit(ui.banner(TAGLINE))
        ui.emit(views.view_guide())
        return

    if a.cmd == "generate":
        from .generate import generate
        _banner(a.db, [ui.paint(f"{a.commits} commits", ui.WHITE), ui.paint(f"seed {a.seed}", ui.WHITE)])
        stats = generate(a.db, a.commits, a.seed,
                         progress=lambda xs: ui.progress(list(xs), "simulating nightly regressions"))
        ui.emit(views.view_generate(stats))
        ui.emit(views.hint("see the project's health", "status"))

    elif a.cmd == "status":
        db = _db(a.db)
        _banner(a.db)
        ui.emit(views.flow_line(["2"]))
        ui.emit(views.view_health(db))
        ui.emit(views.hint("plan the jobs for the next change", "select --touched counter --budget 0.2"))

    elif a.cmd == "select":
        from .engine import plan_regression
        with _status("training risk model and solving ILP"):
            r = plan_regression(_db(a.db), a.commit, a.touched, a.lines, a.budget, a.risk_weight, a.model)
        if a.json:
            print(json.dumps(r, indent=2, default=str))
            return
        ui.emit(views.view_plan(r, a.top))
        ui.emit(views.hint("launch the jobs top to bottom; when results are back", "triage"))

    elif a.cmd == "evaluate":
        db = _db(a.db)
        _banner(a.db, [ui.paint(f"model {a.model}", ui.WHITE)])
        res = _evaluate_all(db, a.budget, a.model, a.warmup)
        ui.emit(views.view_eval(res))
        if a.csv:
            pd.concat(r["per_commit"].assign(budget=r["budget"]) for r in res).to_csv(a.csv, index=False)
            print(ui.paint(f"  per-commit metrics → {a.csv}", ui.GREY))

    elif a.cmd == "triage":
        from .engine import triage
        ui.emit(views.view_triage(triage(_db(a.db), a.commit)))
        ui.emit(views.hint("debug NEW problems first, starting at the suspect commit; rerun infra errors; then",
                           "holes"))

    elif a.cmd == "holes":
        from .engine import coverage_holes
        ui.emit(views.view_holes(coverage_holes(_db(a.db), a.commit)))
        ui.emit(views.hint("check how much the selection can be trusted", "evaluate"))

    elif a.cmd == "dashboard":
        from .engine import coverage_holes, plan_regression, triage
        db = _db(a.db)
        # compute everything first, then print: summary on top, details per workflow step below
        with _status("reading regression history"):
            st = views.health_stats(db)
        with _status("training risk model and solving the job selection"):
            plan = plan_regression(db, a.commit, a.touched, a.lines, a.budget)
        ref = a.commit if a.commit is not None else db.last_commit_idx()
        if a.commit is None:   # triage the most recent commit that actually had design failures
            red = st["runs"].loc[st["runs"].status == "FAIL", "commit_idx"]
            tri_ref = int(red.max()) if len(red) else ref
        else:
            tri_ref = ref
        tri = triage(db, tri_ref)
        holes = coverage_holes(db, ref, [l["run"] for l in plan["launch_order"]])
        evals = None if a.no_eval else _evaluate_all(db, a.eval_budget, "logreg", 20)

        _banner(a.db, [ui.paint(f"budget {a.budget:.0%} of a full regression", ui.WHITE)])
        ui.emit(views.flow_line())
        ui.emit(views.view_glance(st, plan, tri, holes, evals))
        ui.emit(views.view_health(db, st))
        ui.emit(views.view_plan(plan, a.top))
        ui.emit(views.view_triage(tri))
        ui.emit(views.view_holes(holes))
        if evals:
            ui.emit(views.view_eval(evals))
        ui.emit(views.hint("every step on its own, with all its options", "guide"))

    elif a.cmd == "ingest":
        from .ingest import ingest_csv
        print(json.dumps(ingest_csv(a.csv, a.db), indent=2))


if __name__ == "__main__":
    main()
