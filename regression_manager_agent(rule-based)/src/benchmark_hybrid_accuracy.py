"""
benchmark_hybrid_accuracy.py
===========================
Run reproducible accuracy benchmarks for regression test selection methods.

Outputs raw per-run metrics to JSONL and CSV, then can be summarized by
`summarize_benchmark_results.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from phase1_data_loading import load_and_prepare
from phase2_3_feature_engineering import phase_2_3_feature_engineering
from phase5_6_test_selection_agent import (
    budgeted_selection,
    compute_priority_score,
    evaluate_candidate_objective,
    greedy_coverage_selection,
    select_top_k,
)
from tools import run_hybrid_meta_selection


@dataclass
class CandidateRun:
    dataset: str
    method: str
    variant: str
    run_id: int
    objective: float
    feasible: bool
    reason: str
    coverage_ratio: float
    fail_capture_ratio: float
    critical_capture_ratio: float
    redundancy_ratio: float
    runtime_ratio: float
    n_selected: int
    selected_rows: List[int]
    llm_generation_used: bool
    llm_generation_success: Optional[bool]
    llm_generation_count: int
    llm_generation_error: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "method": self.method,
            "variant": self.variant,
            "run_id": self.run_id,
            "objective": self.objective,
            "feasible": self.feasible,
            "reason": self.reason,
            "coverage_ratio": self.coverage_ratio,
            "coverage_gap": max(0.0, 1.0 - self.coverage_ratio),
            "fail_capture_ratio": self.fail_capture_ratio,
            "critical_capture_ratio": self.critical_capture_ratio,
            "redundancy_ratio": self.redundancy_ratio,
            "runtime_ratio": self.runtime_ratio,
            "n_selected": self.n_selected,
            "selected_rows": self.selected_rows,
            "llm_generation_used": self.llm_generation_used,
            "llm_generation_success": self.llm_generation_success,
            "llm_generation_count": self.llm_generation_count,
            "llm_generation_error": self.llm_generation_error,
        }


def _parse_float_list(raw: str) -> List[float]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    if not values:
        raise ValueError("Expected at least one float value.")
    return values


def _parse_int_list(raw: str) -> List[int]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    if not values:
        raise ValueError("Expected at least one int value.")
    return values


def _load_pipeline_df(csv_path: Path) -> pd.DataFrame:
    df = load_and_prepare(str(csv_path))
    df = phase_2_3_feature_engineering(df)
    df = compute_priority_score(df)
    return df


def _maybe_silent(enabled: bool):
    """Silence noisy pipeline prints unless verbose mode is enabled."""
    if enabled:
        return contextlib.nullcontext()
    return contextlib.redirect_stdout(io.StringIO())


def _select_rows(df: pd.DataFrame, rows: Sequence[int]) -> pd.DataFrame:
    if "file_row" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    rows_set = {int(r) for r in rows}
    selected = df[df["file_row"].isin(rows_set)].copy()
    return selected.sort_values("priority_score_final", ascending=False) if "priority_score_final" in selected.columns else selected


def _evaluate(
    *,
    dataset: str,
    method: str,
    variant: str,
    run_id: int,
    selected: pd.DataFrame,
    full_df: pd.DataFrame,
    c_min: float,
    llm_generation: Optional[Dict[str, Any]] = None,
) -> CandidateRun:
    ev = evaluate_candidate_objective(
        selected,
        full_df,
        c_min=c_min,
        candidate_name=f"{method}:{variant}",
    )
    metrics = ev.get("metrics", {})
    llm = llm_generation or {}

    rows: List[int] = []
    if "file_row" in selected.columns:
        rows = [int(v) for v in selected["file_row"].tolist()]

    return CandidateRun(
        dataset=dataset,
        method=method,
        variant=variant,
        run_id=run_id,
        objective=float(ev.get("objective", -1.0)),
        feasible=bool(ev.get("feasible", False)),
        reason=str(ev.get("reason", "unknown")),
        coverage_ratio=float(metrics.get("coverage_ratio", 0.0)),
        fail_capture_ratio=float(metrics.get("fail_capture_ratio", 0.0)),
        critical_capture_ratio=float(metrics.get("critical_capture_ratio", 0.0)),
        redundancy_ratio=float(metrics.get("redundancy_ratio", 0.0)),
        runtime_ratio=float(metrics.get("runtime_ratio", 0.0)),
        n_selected=int(metrics.get("n_selected", len(selected))),
        selected_rows=rows,
        llm_generation_used=bool(llm.get("used", False)),
        llm_generation_success=(None if llm.get("success") is None else bool(llm.get("success"))),
        llm_generation_count=int(llm.get("generated_count", 0) or 0),
        llm_generation_error=llm.get("error"),
    )


def _find_datasets(workspace_root: Path, patterns: Sequence[str]) -> List[Path]:
    found: List[Path] = []
    for pattern in patterns:
        found.extend(workspace_root.glob(pattern))
    unique = sorted({p.resolve() for p in found if p.is_file() and p.suffix.lower() == ".csv"})
    return [Path(p) for p in unique]


def run_benchmark(args: argparse.Namespace) -> Tuple[pd.DataFrame, Path, Path]:
    workspace_root = Path(args.workspace_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    top_k_values = _parse_int_list(args.topk_values)
    budget_values = _parse_float_list(args.budget_values)

    datasets = _find_datasets(workspace_root, args.dataset_patterns)
    if not datasets:
        raise FileNotFoundError(f"No datasets found for patterns: {args.dataset_patterns}")

    all_runs: List[Dict[str, Any]] = []

    for csv_path in datasets:
        dataset_name = csv_path.stem
        print(f"\n=== Benchmarking dataset: {dataset_name} ===")
        with _maybe_silent(args.verbose):
            full_df = _load_pipeline_df(csv_path)

        with _maybe_silent(args.verbose):
            greedy = greedy_coverage_selection(full_df, target_coverage=1.0)
        all_runs.append(
            _evaluate(
                dataset=dataset_name,
                method="engine_greedy",
                variant="coverage_1.0",
                run_id=1,
                selected=greedy,
                full_df=full_df,
                c_min=args.c_min,
            ).to_dict()
        )

        for k in top_k_values:
            with _maybe_silent(args.verbose):
                sel = select_top_k(full_df, k=k)
            all_runs.append(
                _evaluate(
                    dataset=dataset_name,
                    method="engine_top_k",
                    variant=f"k_{k}",
                    run_id=1,
                    selected=sel,
                    full_df=full_df,
                    c_min=args.c_min,
                ).to_dict()
            )

        for b in budget_values:
            with _maybe_silent(args.verbose):
                sel = budgeted_selection(full_df, time_budget=b)
            all_runs.append(
                _evaluate(
                    dataset=dataset_name,
                    method="engine_budgeted",
                    variant=f"budget_{b}",
                    run_id=1,
                    selected=sel,
                    full_df=full_df,
                    c_min=args.c_min,
                ).to_dict()
            )

        for run_id in range(1, args.hybrid_runs + 1):
            with _maybe_silent(args.verbose):
                result = run_hybrid_meta_selection(
                    csv_path=str(csv_path),
                    dut_name="auto",
                    target_coverage=1.0,
                    k=max(top_k_values),
                    time_budget=max(budget_values),
                    c_min=args.c_min,
                    llm_candidate_sets=None,
                    llm_auto_generate=args.hybrid_llm_auto,
                    llm_num_candidates=args.llm_num_candidates,
                    llm_pool_rows=args.llm_pool_rows,
                    llm_timeout_sec=args.llm_timeout_sec,
                    llm_model=args.llm_model,
                )

            if not result.get("success"):
                all_runs.append(
                    {
                        "dataset": dataset_name,
                        "method": "hybrid_meta",
                        "variant": "auto",
                        "run_id": run_id,
                        "objective": -1.0,
                        "feasible": False,
                        "reason": f"hybrid_error:{result.get('error', 'unknown')}",
                        "coverage_ratio": 0.0,
                        "coverage_gap": 1.0,
                        "fail_capture_ratio": 0.0,
                        "critical_capture_ratio": 0.0,
                        "redundancy_ratio": 1.0,
                        "runtime_ratio": 1.0,
                        "n_selected": 0,
                        "selected_rows": [],
                        "llm_generation_used": bool(result.get("llm_generation", {}).get("used", False)),
                        "llm_generation_success": result.get("llm_generation", {}).get("success"),
                        "llm_generation_count": int(result.get("llm_generation", {}).get("generated_count", 0) or 0),
                        "llm_generation_error": result.get("llm_generation", {}).get("error") or result.get("error"),
                    }
                )
                continue

            selected_rows = result.get("selected_rows", [])
            selected_df = _select_rows(full_df, selected_rows)
            all_runs.append(
                _evaluate(
                    dataset=dataset_name,
                    method="hybrid_meta",
                    variant=str(result.get("winner", "auto")),
                    run_id=run_id,
                    selected=selected_df,
                    full_df=full_df,
                    c_min=args.c_min,
                    llm_generation=result.get("llm_generation", {}),
                ).to_dict()
            )

    df_runs = pd.DataFrame(all_runs)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    jsonl_path = output_dir / f"benchmark_runs_{timestamp}.jsonl"
    csv_path = output_dir / f"benchmark_runs_{timestamp}.csv"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in all_runs:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    df_runs.to_csv(csv_path, index=False)

    latest_jsonl = output_dir / "benchmark_runs_latest.jsonl"
    latest_csv = output_dir / "benchmark_runs_latest.csv"
    latest_jsonl.write_text(jsonl_path.read_text(encoding="utf-8"), encoding="utf-8")
    latest_csv.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")

    print("\nBenchmark complete")
    print(f"- Datasets: {len(datasets)}")
    print(f"- Records : {len(df_runs)}")
    print(f"- JSONL   : {jsonl_path}")
    print(f"- CSV     : {csv_path}")

    return df_runs, jsonl_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark regression-selection accuracy metrics.")
    parser.add_argument(
        "--workspace-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Workspace root containing datasets (default: project workspace root).",
    )
    parser.add_argument(
        "--dataset-patterns",
        nargs="+",
        default=["data/*.csv"],
        help="Glob patterns (relative to workspace root) used to discover datasets.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "output" / "accuracy"),
        help="Directory where benchmark artifacts are written.",
    )
    parser.add_argument("--topk-values", default="8,12,20", help="Comma-separated K values for top-k method.")
    parser.add_argument("--budget-values", default="0.2,0.5,0.8", help="Comma-separated runtime budgets.")
    parser.add_argument("--c-min", type=float, default=1.0, help="Coverage hard constraint for feasibility.")
    parser.add_argument("--hybrid-runs", type=int, default=3, help="Number of hybrid runs per dataset.")
    parser.add_argument(
        "--hybrid-llm-auto",
        action="store_true",
        help="Enable LLM auto-candidate generation inside hybrid method.",
    )
    parser.add_argument("--llm-num-candidates", type=int, default=3, help="LLM candidate sets per hybrid run.")
    parser.add_argument("--llm-pool-rows", type=int, default=120, help="LLM candidate source-pool size.")
    parser.add_argument("--llm-timeout-sec", type=int, default=45, help="LLM timeout in seconds.")
    parser.add_argument("--llm-model", default=None, help="Optional model override for LLM generation.")
    parser.add_argument("--verbose", action="store_true", help="Print full pipeline logs for each run.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
