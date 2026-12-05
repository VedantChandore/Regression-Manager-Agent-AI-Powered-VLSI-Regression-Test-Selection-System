"""Command-line entry point: python -m regman <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DB = str(Path(__file__).resolve().parents[1] / "output" / "regman" / "regression.db")


def _db(path):
    from .store import RegressionDB
    if not Path(path).exists():
        sys.exit(f"{path} does not exist; run `python -m regman generate --db {path}` first")
    return RegressionDB(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="regman", description="Change-aware, risk-based regression manager")
    sub = ap.add_subparsers(dest="cmd", required=True)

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

    i = sub.add_parser("ingest", help="import a legacy CSV")
    i.add_argument("csv")
    i.add_argument("--db", default=str(Path(DEFAULT_DB).with_name("legacy.db")))

    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    if a.cmd == "generate":
        from .generate import generate
        print(json.dumps(generate(a.db, a.commits, a.seed), indent=2))
    elif a.cmd == "select":
        from .engine import plan_regression
        r = plan_regression(_db(a.db), a.commit, a.touched, a.lines, a.budget, a.risk_weight, a.model)
        if a.json:
            print(json.dumps(r, indent=2, default=str))
            return
        c, s = r["commit"], r["selection"]
        print(f"commit {c['idx']}: {c['message']}  touched={c['touched']}")
        print(f"model={r['model']['kind']} (trained on {r['model']['trained_on_runs']} runs, "
              f"{r['model']['positives']} failures)  solver={s['solver']}")
        print(f"selected {s['n_selected']} runs, {s['runtime_s']:.0f}s of {s['full_runtime_s']:.0f}s "
              f"({s['runtime_pct']:.1f}%), coverage {s['coverage_pct']:.1f}%, "
              f"risk captured {s['risk_captured_pct']:.1f}%, expected failures {s['expected_failures']:.2f}")
        for l in r["launch_order"]:
            print(f"  {l['rank']:>2}. {l['run']:<22} p={l['risk']:.3f} {l['exp_runtime_s']:>7.1f}s  {'; '.join(l['why'])}")
        if r["missed_bins"]:
            print(f"  bins not covered by this selection: {len(r['missed_bins'])} (e.g. {r['missed_bins'][:3]})")
    elif a.cmd == "evaluate":
        from .evaluate import evaluate
        from .risk import build_features
        db = _db(a.db)
        feats = build_features(db)
        frames = []
        for b in a.budget:
            r = evaluate(db, budget=b, warmup=a.warmup, model=a.model, feats=feats)
            print(f"\nbudget {b:.0%}  ({r['commits_evaluated']} commits, {r['commits_with_failures']} with failures, "
                  f"{r['commits_with_new_bugs']} introducing a bug)")
            print(r["summary"].to_string())
            frames.append(r["per_commit"].assign(budget=b))
        if a.csv:
            pd.concat(frames).to_csv(a.csv, index=False)
            print(f"\nper-commit metrics → {a.csv}")
    elif a.cmd == "triage":
        from .engine import triage
        r = triage(_db(a.db), a.commit)
        print(f"commit {r['commit']}: {r['runs']} runs, {r['failing']} FAIL, {r['infra_errors']} infra ERROR")
        for b in r["buckets"]:
            print(f"\n[{b['status']}] x{b['count']}  {b['signature']}")
            print(f"   tests: {', '.join(b['tests'])}")
            for sc in b.get("suspect_commits", []):
                print(f"   suspect: #{sc['idx']} {sc['sha'][:8]} {sc['author']}: {sc['message']}")
    elif a.cmd == "holes":
        from .engine import coverage_holes
        r = coverage_holes(_db(a.db), a.commit)
        print(f"{r['scope']}: {r['hit']}/{r['universe']} bins ({r['coverage_pct']}%)")
        for item, bins in r["holes"].items():
            print(f"  {item}: {', '.join(bins)}")
    elif a.cmd == "ingest":
        from .ingest import ingest_csv
        print(json.dumps(ingest_csv(a.csv, a.db), indent=2))


if __name__ == "__main__":
    main()
