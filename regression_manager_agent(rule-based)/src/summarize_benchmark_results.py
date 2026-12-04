"""
summarize_benchmark_results.py
==============================
Aggregate benchmark records and produce a company-ready accuracy summary.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


def _load_records(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    if not records:
        raise ValueError(f"No records found in {path}")
    return pd.DataFrame(records)


def _safe_mean(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    return float(series.mean())


def _compute_regret_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for dataset, g in df.groupby("dataset"):
        feasible = g[g["feasible"] == True].copy()  # noqa: E712
        oracle_pool = feasible if not feasible.empty else g
        oracle = oracle_pool.sort_values("objective", ascending=False).iloc[0]

        oracle_obj = float(oracle["objective"])
        oracle_cov = float(oracle["coverage_ratio"])
        oracle_n = int(oracle["n_selected"])
        oracle_fail = float(oracle["fail_capture_ratio"])
        oracle_crit = float(oracle["critical_capture_ratio"])

        # Compare hybrid against the best engine run that satisfies the hard
        # constraint; infeasible runs are not valid alternatives.
        engines = g[g["method"].str.startswith("engine_")]
        best_engine_pool = engines[engines["feasible"] == True]  # noqa: E712
        if best_engine_pool.empty:
            best_engine_pool = engines
        if best_engine_pool.empty:
            best_engine_obj = float("nan")
        else:
            best_engine_obj = float(best_engine_pool["objective"].max())

        for _, r in g.iterrows():
            objective = float(r["objective"])
            coverage = float(r["coverage_ratio"])
            n_selected = int(r["n_selected"])
            fail_cap = float(r["fail_capture_ratio"])
            crit_cap = float(r["critical_capture_ratio"])

            rows.append(
                {
                    "dataset": dataset,
                    "method": r["method"],
                    "variant": r["variant"],
                    "run_id": int(r["run_id"]),
                    "feasible": bool(r["feasible"]),
                    "objective": objective,
                    "coverage_ratio": coverage,
                    "n_selected": n_selected,
                    "fail_capture_ratio": fail_cap,
                    "critical_capture_ratio": crit_cap,
                    "objective_regret": max(0.0, oracle_obj - objective),
                    "coverage_gap": max(0.0, oracle_cov - coverage),
                    "size_regret": max(0, n_selected - oracle_n),
                    "fail_regret": max(0.0, oracle_fail - fail_cap),
                    "critical_regret": max(0.0, oracle_crit - crit_cap),
                    "hybrid_uplift_vs_best_engine": (
                        objective - best_engine_obj if r["method"] == "hybrid_meta" and pd.notna(best_engine_obj) else 0.0
                    ),
                }
            )

    return pd.DataFrame(rows)


def _method_aggregate(df_regret: pd.DataFrame) -> pd.DataFrame:
    aggs: List[Dict[str, Any]] = []

    for method, g in df_regret.groupby("method"):
        aggs.append(
            {
                "method": method,
                "runs": int(len(g)),
                "hcr": _safe_mean(g["feasible"].astype(float)),
                "mean_objective": _safe_mean(g["objective"]),
                "mean_coverage_ratio": _safe_mean(g["coverage_ratio"]),
                "mean_objective_regret": _safe_mean(g["objective_regret"]),
                "mean_coverage_gap": _safe_mean(g["coverage_gap"]),
                "mean_size_regret": _safe_mean(g["size_regret"]),
                "mean_fail_regret": _safe_mean(g["fail_regret"]),
                "mean_critical_regret": _safe_mean(g["critical_regret"]),
                "mean_hybrid_uplift_vs_best_engine": _safe_mean(g["hybrid_uplift_vs_best_engine"]),
            }
        )

    out = pd.DataFrame(aggs)
    if not out.empty:
        out = out.sort_values(["hcr", "mean_objective"], ascending=[False, False])
    return out


def _dataset_winner_table(df_regret: pd.DataFrame) -> pd.DataFrame:
    winners: List[Dict[str, Any]] = []

    for dataset, g in df_regret.groupby("dataset"):
        feasible = g[g["feasible"] == True]  # noqa: E712
        pool = feasible if not feasible.empty else g   # winner must meet c_min
        best = pool.sort_values("objective", ascending=False).iloc[0]
        winners.append(
            {
                "dataset": dataset,
                "winner_method": best["method"],
                "winner_variant": best["variant"],
                "winner_run_id": int(best["run_id"]),
                "winner_objective": float(best["objective"]),
                "winner_feasible": bool(best["feasible"]),
                "winner_coverage_ratio": float(best["coverage_ratio"]),
                "winner_n_selected": int(best["n_selected"]),
            }
        )

    return pd.DataFrame(winners).sort_values("dataset") if winners else pd.DataFrame()


def _to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no data)"

    # Avoid optional dependency on tabulate used by pandas.to_markdown.
    cols = list(df.columns)
    rows: List[List[str]] = []
    for _, r in df.iterrows():
        row_vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                row_vals.append(f"{v:.6f}" if abs(v) < 1000 else f"{v:.2f}")
            else:
                row_vals.append(str(v))
        rows.append(row_vals)

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([header, sep] + body)


def _build_report(
    *,
    input_path: Path,
    df_raw: pd.DataFrame,
    df_regret: pd.DataFrame,
    df_method: pd.DataFrame,
    df_winners: pd.DataFrame,
) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    hybrid = df_method[df_method["method"] == "hybrid_meta"]
    hybrid_hcr = float(hybrid["hcr"].iloc[0]) if not hybrid.empty else 0.0
    hybrid_regret = float(hybrid["mean_objective_regret"].iloc[0]) if not hybrid.empty else 0.0

    lines: List[str] = []
    lines.append("# Regression Selection Accuracy Report")
    lines.append("")
    lines.append(f"Generated: {generated}")
    lines.append(f"Source: {input_path}")
    lines.append(f"Total benchmark records: {len(df_raw)}")
    lines.append("")

    lines.append("## Executive Metrics")
    lines.append("")
    lines.append(f"- Hybrid Hard-Constraint Rate (HCR): {hybrid_hcr:.3f}")
    lines.append(f"- Hybrid Mean Objective Regret: {hybrid_regret:.6f}")
    lines.append(f"- Datasets Evaluated: {df_raw['dataset'].nunique()}")
    lines.append(f"- Methods Evaluated: {df_raw['method'].nunique()}")
    lines.append("")

    lines.append("## Method-Level Aggregate")
    lines.append("")
    lines.append(_to_markdown_table(df_method))
    lines.append("")

    lines.append("## Dataset Winners")
    lines.append("")
    lines.append(_to_markdown_table(df_winners))
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- HCR = fraction of runs meeting coverage hard constraint.")
    lines.append("- Objective regret compares each run to the per-dataset oracle in the evaluated pool.")
    lines.append("- Coverage gap, fail regret, and critical regret are relative to the same oracle.")

    return "\n".join(lines)


def summarize(input_path: Path, output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    df_raw = _load_records(input_path)
    required = {
        "dataset",
        "method",
        "variant",
        "run_id",
        "feasible",
        "objective",
        "coverage_ratio",
        "n_selected",
        "fail_capture_ratio",
        "critical_capture_ratio",
    }
    missing = required - set(df_raw.columns)
    if missing:
        raise ValueError(f"Input file missing required columns: {sorted(missing)}")

    df_regret = _compute_regret_table(df_raw)
    df_method = _method_aggregate(df_regret)
    df_winners = _dataset_winner_table(df_regret)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    regret_csv = output_dir / f"benchmark_regret_{timestamp}.csv"
    method_csv = output_dir / f"benchmark_method_summary_{timestamp}.csv"
    winner_csv = output_dir / f"benchmark_dataset_winners_{timestamp}.csv"
    report_md = output_dir / f"accuracy_report_{timestamp}.md"

    df_regret.to_csv(regret_csv, index=False)
    df_method.to_csv(method_csv, index=False)
    df_winners.to_csv(winner_csv, index=False)

    report = _build_report(
        input_path=input_path,
        df_raw=df_raw,
        df_regret=df_regret,
        df_method=df_method,
        df_winners=df_winners,
    )
    report_md.write_text(report, encoding="utf-8")

    # Latest pointers
    (output_dir / "benchmark_regret_latest.csv").write_text(regret_csv.read_text(encoding="utf-8"), encoding="utf-8")
    (output_dir / "benchmark_method_summary_latest.csv").write_text(method_csv.read_text(encoding="utf-8"), encoding="utf-8")
    (output_dir / "benchmark_dataset_winners_latest.csv").write_text(winner_csv.read_text(encoding="utf-8"), encoding="utf-8")
    (output_dir / "accuracy_report_latest.md").write_text(report, encoding="utf-8")

    print("Summary complete")
    print(f"- Regret CSV : {regret_csv}")
    print(f"- Method CSV : {method_csv}")
    print(f"- Winner CSV : {winner_csv}")
    print(f"- Report MD  : {report_md}")

    return df_regret, df_method, df_winners, report_md


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize benchmark records into accuracy report.")
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[1] / "output" / "accuracy" / "benchmark_runs_latest.csv"),
        help="Path to benchmark input (.csv or .jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "output" / "accuracy"),
        help="Directory for summary artifacts.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    summarize(input_path, output_dir)


if __name__ == "__main__":
    main()
