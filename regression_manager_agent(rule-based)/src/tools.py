"""
tools.py
========
Tool implementations for the LLM agent.
Wraps the existing pipeline functions (phase1, phase2_3, phase5_6) as callable tools.
Supports any digital circuit - auto-detects state columns from CSV.
"""

import json
import os
import re
import sys
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional
from pathlib import Path

import pandas as pd
from openai import OpenAI

# Import existing pipeline modules
try:
    from phase1_data_loading import load_and_prepare
    from phase2_3_feature_engineering import phase_2_3_feature_engineering
    from phase5_6_test_selection_agent import (
        compute_priority_score,
        greedy_coverage_selection,
        select_top_k,
        budgeted_selection,
        summarize_selection,
        rank_candidate_sets,
    )
except ImportError:
    from src.phase1_data_loading import load_and_prepare
    from src.phase2_3_feature_engineering import phase_2_3_feature_engineering
    from src.phase5_6_test_selection_agent import (
        compute_priority_score,
        greedy_coverage_selection,
        select_top_k,
        budgeted_selection,
        summarize_selection,
        rank_candidate_sets,
    )


# Global cache: stores processed DataFrames and selections between tool calls
_cache = {}
# Cache key of the most recent selection (used when dut_name="auto")
_last_selection_key: Optional[str] = None


def _store_selection(cached: dict, selected: pd.DataFrame, summary: dict) -> None:
    """Record a selection on its cache entry and remember it as the latest."""
    global _last_selection_key
    cached["selection"] = selected
    cached["summary"] = summary
    for key, entry in _cache.items():
        if entry is cached:
            _last_selection_key = key
            break


def _detect_dut_name(csv_path: str) -> str:
    """
    Auto-detect DUT name from CSV filename.

    Examples:
        jk_flipflop.csv -> jk_flipflop
        jk_ff_results.csv -> jk_ff
        half_adder_dataset.csv -> half_adder
        t_ff_dataset.csv -> t_ff
    """
    filename = Path(csv_path).stem  # Remove extension

    # Common suffixes to remove
    suffixes = ["_dataset", "_data", "_results", "_training", "_regression", "_test"]
    name = filename.lower()

    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break

    # Clean up
    name = re.sub(r'[^a-z0-9_]', '_', name)
    name = re.sub(r'_+', '_', name).strip('_')

    return name or "circuit"


def _resolve_csv_path(csv_path: str) -> Path:
    """Resolve CSV path, checking common locations."""
    path = Path(csv_path)
    if path.exists():
        return path

    # Extract filename if path already contains "data/"
    csv_filename = csv_path
    if csv_path.startswith("data/"):
        csv_filename = csv_path[5:]  # Remove "data/" prefix

    # Try relative to common locations
    possible_paths = [
        # If path already starts with "data/", try without duplication
        Path(__file__).parent.parent.parent / csv_path,        # From project root
        Path(__file__).parent.parent / csv_path,               # From agent dir
        # Try adding data/ to just the filename
        Path(__file__).parent.parent.parent / "data" / csv_filename,  # proj_root/data/file
        Path(__file__).parent.parent / "data" / csv_filename,         # agent_dir/data/file
        Path(__file__).parent / csv_path,                             # From src/
    ]

    for p in possible_paths:
        if p.exists():
            return p

    return path  # Return original, will fail later with clear error


def _get_or_load_df(csv_path: str, dut_name: str):
    """Get cached DataFrame or load and process it."""
    cache_key = f"{dut_name}:{csv_path}"

    if cache_key not in _cache:
        path = _resolve_csv_path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        # Run full pipeline
        df = load_and_prepare(str(path))
        df = phase_2_3_feature_engineering(df)
        df = compute_priority_score(df)

        _cache[cache_key] = {
            "df": df,
            "csv_path": str(path),
            "selection": None
        }

    return _cache[cache_key]


# =============================================================================
# TOOL: run_greedy_coverage_selection
# =============================================================================

def run_greedy_coverage_selection(
    csv_path: str,
    target_coverage: float = 1.0,
    dut_name: str = "auto"
) -> dict:
    """
    Run greedy set-cover selection using the existing phase5_6 pipeline.

    Args:
        csv_path: Path to regression CSV
        target_coverage: Target coverage fraction (0.0 to 1.0)
        dut_name: Device name for caching (auto-detected if "auto")

    Returns:
        Dict with selection results
    """
    try:
        # Auto-detect DUT name if not specified
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]

        # Run greedy selection
        selected = greedy_coverage_selection(df, target_coverage=target_coverage)
        summary = summarize_selection(selected, df)

        _store_selection(cached, selected, summary)

        # Format for LLM
        return {
            "success": True,
            "dut_name": dut_name,
            "csv_path": cached["csv_path"],
            "mode": "greedy_coverage",
            "target_coverage": target_coverage,
            "tests_selected": summary["n_selected"],
            "total_tests_available": len(df),
            "state_coverage_pct": summary.get("state_coverage_pct", 0),
            "states_covered": summary.get("n_states_covered", 0),
            "states_total": summary.get("n_universe", 0),
            "fail_cases": summary.get("n_fail_cases", 0),
            "pass_cases": summary.get("n_pass_cases", 0),
            "reset_cases": summary.get("n_reset_cases", 0),
            "mean_priority_score": summary.get("mean_priority_score", 0),
            "total_runtime_cost": summary.get("total_runtime", 0),
            "missing_states": summary.get("missing_states", []),
            "selected_rows": selected["file_row"].tolist() if "file_row" in selected.columns else []
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


# =============================================================================
# TOOL: run_top_k_selection
# =============================================================================

def run_top_k_selection(
    csv_path: str,
    k: int = 20,
    dut_name: str = "auto"
) -> dict:
    """
    Select top-k tests by priority score.

    Args:
        csv_path: Path to regression CSV
        k: Number of tests to select
        dut_name: Device name for caching (auto-detected if "auto")

    Returns:
        Dict with selection results
    """
    try:
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]

        selected = select_top_k(df, k=k)
        summary = summarize_selection(selected, df)

        _store_selection(cached, selected, summary)

        return {
            "success": True,
            "dut_name": dut_name,
            "mode": "top_k",
            "k": k,
            "tests_selected": summary["n_selected"],
            "state_coverage_pct": summary.get("state_coverage_pct", 0),
            "states_covered": summary.get("n_states_covered", 0),
            "states_total": summary.get("n_universe", 0),
            "fail_cases": summary.get("n_fail_cases", 0),
            "pass_cases": summary.get("n_pass_cases", 0),
            "reset_cases": summary.get("n_reset_cases", 0),
            "missing_states_count": len(summary.get("missing_states", [])),
            "selected_rows": selected["file_row"].tolist() if "file_row" in selected.columns else []
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


# =============================================================================
# TOOL: run_budgeted_selection
# =============================================================================

def run_budgeted_selection(
    csv_path: str,
    time_budget: float = 0.5,
    dut_name: str = "auto"
) -> dict:
    """
    Select tests within a time budget.

    Args:
        csv_path: Path to regression CSV
        time_budget: Time budget as a fraction of full-suite runtime (0..1)
        dut_name: Device name for caching (auto-detected if "auto")

    Returns:
        Dict with selection results
    """
    try:
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]

        selected = budgeted_selection(df, time_budget=time_budget)
        summary = summarize_selection(selected, df)

        _store_selection(cached, selected, summary)

        return {
            "success": True,
            "dut_name": dut_name,
            "mode": "budgeted",
            "time_budget": time_budget,
            "tests_selected": summary["n_selected"],
            "state_coverage_pct": summary.get("state_coverage_pct", 0),
            "total_runtime_used": summary.get("total_runtime", 0),
            "fail_cases": summary.get("n_fail_cases", 0),
            "pass_cases": summary.get("n_pass_cases", 0),
            "reset_cases": summary.get("n_reset_cases", 0),
            "selected_rows": selected["file_row"].tolist() if "file_row" in selected.columns else []
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


# =============================================================================
# TOOL: get_selection_summary
# =============================================================================

def get_selection_summary(dut_name: str = "auto") -> dict:
    """
    Get summary of the last selection for a DUT.

    Args:
        dut_name: Device name

    Returns:
        Dict with summary
    """
    # Find cached entry for this DUT ("auto" → most recent selection)
    if dut_name == "auto":
        matching = [_last_selection_key] if _last_selection_key in _cache else []
        if matching:
            dut_name = matching[0].split(":", 1)[0]
    else:
        matching = [k for k in _cache if k.startswith(f"{dut_name}:")]

    if not matching:
        return {
            "success": False,
            "error": f"No selection found for '{dut_name}'. Run a selection first."
        }

    cached = _cache[matching[0]]
    if cached.get("selection") is None:
        return {
            "success": False,
            "error": f"Data loaded for '{dut_name}' but no selection run yet."
        }

    summary = cached.get("summary", {})
    selected = cached["selection"]

    # Build human-readable summary
    lines = [
        f"Selection Summary for {dut_name}",
        "=" * 45,
        f"Tests selected: {summary.get('n_selected', len(selected))}",
        f"State coverage: {summary.get('n_states_covered', '?')}/{summary.get('n_universe', '?')} "
        f"({summary.get('state_coverage_pct', '?')}%)",
        "",
        "Result breakdown:",
        f"  FAIL:  {summary.get('n_fail_cases', '?')}",
        f"  PASS:  {summary.get('n_pass_cases', '?')}",
        f"  RESET: {summary.get('n_reset_cases', '?')}",
        "",
        f"Mean priority score: {summary.get('mean_priority_score', '?')}",
        f"Total runtime cost:  {summary.get('total_runtime', '?')}",
    ]

    missing = summary.get("missing_states", [])
    if missing:
        lines.append("")
        lines.append(f"Missing states ({len(missing)}):")
        for state in missing[:5]:
            lines.append(f"  - {state}")
        if len(missing) > 5:
            lines.append(f"  ... and {len(missing) - 5} more")
    else:
        lines.append("")
        lines.append("All functional states covered.")

    return {
        "success": True,
        "dut_name": dut_name,
        "summary_text": "\n".join(lines),
        "summary_data": summary
    }


# =============================================================================
# TOOL: get_dataset_info
# =============================================================================

def get_dataset_info(csv_path: str, dut_name: str = "auto") -> dict:
    """
    Get information about the dataset without running selection.

    Args:
        csv_path: Path to regression CSV
        dut_name: Device name (auto-detected if "auto")

    Returns:
        Dict with dataset information
    """
    try:
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]

        # Extract unique values for key columns
        info = {
            "success": True,
            "csv_path": cached["csv_path"],
            "total_rows": len(df),
            "columns": list(df.columns),
        }

        # Result breakdown
        if "result" in df.columns:
            result_counts = df["result"].value_counts().to_dict()
            info["result_distribution"] = result_counts

        # Input value ranges
        for col in ["j", "k", "rst", "q"]:
            if col in df.columns:
                info[f"{col}_values"] = sorted(df[col].unique().tolist())

        # Coverage stats
        if "coverage" in df.columns:
            info["coverage_min"] = float(df["coverage"].min())
            info["coverage_max"] = float(df["coverage"].max())
            info["coverage_mean"] = float(df["coverage"].mean())

        # Seed info
        if "seed" in df.columns:
            info["unique_seeds"] = int(df["seed"].nunique())
            info["seed_range"] = [int(df["seed"].min()), int(df["seed"].max())]

        return info

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


# =============================================================================
# TOOL: compare_selection_modes
# =============================================================================

def compare_selection_modes(
    csv_path: str,
    k: int = 20,
    time_budget: float = 0.5,
    dut_name: str = "auto"
) -> dict:
    """
    Compare all three selection modes on the same dataset.

    Args:
        csv_path: Path to regression CSV
        k: Number of tests for top_k mode
        time_budget: Budget for budgeted mode
        dut_name: Device name (auto-detected if "auto")

    Returns:
        Dict comparing all three modes
    """
    try:
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]

        results = {}

        # Greedy coverage
        sel_greedy = greedy_coverage_selection(df, target_coverage=1.0)
        sum_greedy = summarize_selection(sel_greedy, df)
        results["greedy_coverage"] = {
            "tests_selected": sum_greedy["n_selected"],
            "state_coverage_pct": sum_greedy.get("state_coverage_pct", 0),
            "total_runtime": sum_greedy.get("total_runtime", 0),
        }

        # Top-k
        sel_topk = select_top_k(df, k=k)
        sum_topk = summarize_selection(sel_topk, df)
        results["top_k"] = {
            "k": k,
            "tests_selected": sum_topk["n_selected"],
            "state_coverage_pct": sum_topk.get("state_coverage_pct", 0),
            "total_runtime": sum_topk.get("total_runtime", 0),
            "missing_states": len(sum_topk.get("missing_states", [])),
        }

        # Budgeted
        sel_budget = budgeted_selection(df, time_budget=time_budget)
        sum_budget = summarize_selection(sel_budget, df)
        results["budgeted"] = {
            "time_budget": time_budget,
            "tests_selected": sum_budget["n_selected"],
            "state_coverage_pct": sum_budget.get("state_coverage_pct", 0),
            "total_runtime": sum_budget.get("total_runtime", 0),
        }

        # Recommendation
        if sum_greedy.get("state_coverage_pct", 0) == 100:
            recommendation = "greedy_coverage"
            reason = "Achieves 100% state coverage with minimum tests."
        elif sum_topk.get("state_coverage_pct", 0) >= 95:
            recommendation = "top_k"
            reason = f"Top-{k} achieves {sum_topk.get('state_coverage_pct')}% coverage."
        else:
            recommendation = "greedy_coverage"
            reason = "Other modes miss too many states."

        return {
            "success": True,
            "dut_name": dut_name,
            "comparison": results,
            "recommendation": recommendation,
            "reason": reason
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def _ensure_selection_for_report(
    csv_path: str,
    dut_name: str,
    selection_mode: str,
    target_coverage: float,
    k: int,
    time_budget: float,
) -> Dict[str, Any]:
    """
    Ensure a selection exists for report generation.
    Returns a normalized result payload containing selection metrics.
    """
    if selection_mode == "current":
        matches = [ck for ck in _cache if ck.startswith(f"{dut_name}:")]
        if matches:
            cached = _cache[matches[0]]
            if cached.get("selection") is not None and cached.get("summary") is not None:
                summary = cached["summary"]
                selected = cached["selection"]
                return {
                    "success": True,
                    "dut_name": dut_name,
                    "mode": "current",
                    "csv_path": cached.get("csv_path", csv_path),
                    "tests_selected": summary.get("n_selected", len(selected)),
                    "total_tests_available": len(cached.get("df", selected)),
                    "state_coverage_pct": summary.get("state_coverage_pct", 0),
                    "states_covered": summary.get("n_states_covered", 0),
                    "states_total": summary.get("n_universe", 0),
                    "fail_cases": summary.get("n_fail_cases", 0),
                    "pass_cases": summary.get("n_pass_cases", 0),
                    "reset_cases": summary.get("n_reset_cases", 0),
                    "total_runtime_cost": summary.get("total_runtime", 0),
                    "critical_combos_hit": summary.get("critical_combos_hit", 0),
                    "critical_combos_total": summary.get("critical_combos_total", 0),
                    "missing_states": summary.get("missing_states", []),
                    "selected_rows": selected["file_row"].tolist() if "file_row" in selected.columns else [],
                }

        # Fallback when no previous selection exists.
        selection_mode = "greedy"

    if selection_mode == "greedy":
        return run_greedy_coverage_selection(
            csv_path=csv_path,
            target_coverage=target_coverage,
            dut_name=dut_name,
        )
    if selection_mode == "top_k":
        return run_top_k_selection(
            csv_path=csv_path,
            k=k,
            dut_name=dut_name,
        )
    if selection_mode == "budgeted":
        return run_budgeted_selection(
            csv_path=csv_path,
            time_budget=time_budget,
            dut_name=dut_name,
        )
    if selection_mode == "hybrid_meta":
        return run_hybrid_meta_selection(
            csv_path=csv_path,
            dut_name=dut_name,
            target_coverage=target_coverage,
            k=k,
            time_budget=time_budget,
            llm_auto_generate=False,
        )

    return {
        "success": False,
        "error": f"Unknown selection_mode: {selection_mode}. Use one of current|greedy|top_k|budgeted|hybrid_meta"
    }


def _build_report_row_snapshot(selected_df: pd.DataFrame, max_rows: int = 25) -> List[Dict[str, Any]]:
    """Create compact per-row evidence for LLM report analysis."""
    if selected_df.empty:
        return []

    work = selected_df.copy()
    if "priority_score_final" in work.columns:
        work = work.sort_values("priority_score_final", ascending=False)

    key_cols = [
        "file_row", "state_key", "result", "priority_score_final", "coverage_norm",
        "fail_rate_combo", "is_critical", "runtime_cost", "runtime_norm",
        "j", "k", "rst", "q",
    ]
    dynamic_cols = [c for c in ["a", "b", "cin", "sum", "cout", "state", "next_state"] if c in work.columns]
    cols = [c for c in key_cols if c in work.columns] + dynamic_cols

    rows: List[Dict[str, Any]] = []
    for _, r in work.head(max_rows).iterrows():
        item: Dict[str, Any] = {}
        for c in cols:
            v = r.get(c)
            if pd.isna(v):
                continue
            if isinstance(v, (int, float)):
                item[c] = float(v) if isinstance(v, float) else int(v)
            else:
                item[c] = str(v)
        rows.append(item)
    return rows


def _infer_domain_type(df: pd.DataFrame) -> str:
    """Infer broad DUT domain class for better LLM grounding."""
    cols = {str(c).lower() for c in df.columns}
    sequential_markers = {"q", "clk", "clock", "rst", "reset", "state", "next_state", "enable"}
    if cols & sequential_markers:
        return "sequential_digital_logic"
    return "combinational_digital_logic"


def _generate_llm_report_sections(
    *,
    dut_name: str,
    selection_mode: str,
    csv_path: str,
    summary: Dict[str, Any],
    selection: Dict[str, Any],
    row_snapshot: List[Dict[str, Any]],
    df_columns: List[str],
    domain_type: str,
    llm_model: Optional[str],
) -> Dict[str, Any]:
    """Generate report narrative and analysis sections using LLM."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return {
            "success": False,
            "error": "OPENROUTER_API_KEY is required for LLM-based PDF report generation.",
        }

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    model = llm_model or os.getenv("OPENROUTER_MODEL", "qwen/qwen3-8b").strip()

    system_prompt = (
        "You are a senior VLSI verification and regression optimization analyst. "
        "Produce concise, technical, evidence-based report sections from structured input data. "
        "Do not invent metrics. Use only provided evidence."
    )

    payload = {
        "dut_name": dut_name,
        "selection_mode": selection_mode,
        "csv_path": csv_path,
        "domain_type": domain_type,
        "dataset_columns": df_columns,
        "selection_summary": {
            "tests_selected": selection.get("tests_selected", summary.get("n_selected", 0)),
            "total_tests_available": selection.get("total_tests_available", 0),
            "state_coverage_pct": selection.get("state_coverage_pct", summary.get("state_coverage_pct", 0)),
            "states_covered": selection.get("states_covered", summary.get("n_states_covered", 0)),
            "states_total": selection.get("states_total", summary.get("n_universe", 0)),
            "fail_cases": selection.get("fail_cases", summary.get("n_fail_cases", 0)),
            "pass_cases": selection.get("pass_cases", summary.get("n_pass_cases", 0)),
            "reset_cases": selection.get("reset_cases", summary.get("n_reset_cases", 0)),
            "total_runtime_cost": selection.get("total_runtime_cost", summary.get("total_runtime", 0)),
            "objective": selection.get("objective"),
            "missing_states": selection.get("missing_states", summary.get("missing_states", [])),
        },
        "selected_test_rows_evidence": row_snapshot,
        "instructions": {
            "tone": "technical_professional",
            "include_selected_case_analysis": True,
            "max_selected_cases_to_explain": min(15, len(row_snapshot)),
            "focus": [
                "functional-state coverage sufficiency",
                "fault-detection relevance",
                "critical path and reset behavior",
                "runtime-efficiency tradeoffs",
                "risk areas and verification gaps",
            ],
        },
        "output_schema": {
            "executive_summary": "string",
            "technical_domain_analysis": ["string"],
            "selected_test_case_analysis": [
                {"file_row": "int", "analysis": "string"}
            ],
            "overall_relevant_information": ["string"],
            "recommendations": ["string"],
            "risks_and_limitations": ["string"],
        },
    }

    user_prompt = (
        "Generate JSON only following output_schema exactly. "
        "Each item must be grounded in the provided metrics/rows evidence. "
        "Keep each bullet concise and technical.\n\n"
        + json.dumps(payload)
    )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60,
            default_headers={
                "HTTP-Referer": "https://github.com/ust-regression-agent",
                "X-Title": "UST Regression Manager Agent",
            },
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = (resp.choices[0].message.content or "").strip()
        parsed = _extract_json_object(content)
        if not parsed:
            return {
                "success": False,
                "error": "LLM report response was not valid JSON.",
            }

        # Normalize key fields to keep downstream PDF writer stable.
        out = {
            "success": True,
            "model": model,
            "executive_summary": str(parsed.get("executive_summary", "")).strip(),
            "technical_domain_analysis": [str(x).strip() for x in parsed.get("technical_domain_analysis", []) if str(x).strip()],
            "selected_test_case_analysis": [],
            "overall_relevant_information": [str(x).strip() for x in parsed.get("overall_relevant_information", []) if str(x).strip()],
            "recommendations": [str(x).strip() for x in parsed.get("recommendations", []) if str(x).strip()],
            "risks_and_limitations": [str(x).strip() for x in parsed.get("risks_and_limitations", []) if str(x).strip()],
        }

        for item in parsed.get("selected_test_case_analysis", []):
            if not isinstance(item, dict):
                continue
            try:
                fr = int(item.get("file_row"))
            except Exception:
                continue
            analysis = str(item.get("analysis", "")).strip()
            if analysis:
                out["selected_test_case_analysis"].append({"file_row": fr, "analysis": analysis})

        return out
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


def generate_pdf_report(
    csv_path: str,
    dut_name: str = "auto",
    selection_mode: str = "current",
    target_coverage: float = 1.0,
    k: int = 20,
    time_budget: float = 0.5,
    llm_model: Optional[str] = None,
    output_path: Optional[str] = None,
) -> dict:
    """
    Generate a PDF report where analysis sections are authored by the LLM from selection evidence.

    selection_mode:
      - current: use cached latest selection for DUT, fallback to greedy if not available
      - greedy | top_k | budgeted | hybrid_meta: run that mode before report generation
    """
    try:
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.pdfgen import canvas
            from reportlab.lib.units import mm
        except Exception:
            return {
                "success": False,
                "error": "reportlab is required for PDF generation. Install with: pip install reportlab"
            }

        # Ensure data is loaded and selection context is available.
        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]
        selection = _ensure_selection_for_report(
            csv_path=csv_path,
            dut_name=dut_name,
            selection_mode=selection_mode,
            target_coverage=target_coverage,
            k=k,
            time_budget=time_budget,
        )
        if not selection.get("success"):
            return selection

        selected_rows = list(selection.get("selected_rows", []))
        selected_df = _select_rows(df, selected_rows)
        summary = summarize_selection(selected_df, df) if not selected_df.empty else {}
        row_snapshot = _build_report_row_snapshot(selected_df, max_rows=25)
        domain_type = _infer_domain_type(df)

        llm_sections = _generate_llm_report_sections(
            dut_name=dut_name,
            selection_mode=str(selection.get("mode", selection_mode)),
            csv_path=str(selection.get("csv_path", cached.get("csv_path", csv_path))),
            summary=summary,
            selection=selection,
            row_snapshot=row_snapshot,
            df_columns=[str(c) for c in df.columns],
            domain_type=domain_type,
            llm_model=llm_model,
        )
        if not llm_sections.get("success"):
            return {
                "success": False,
                "error": f"LLM report generation failed: {llm_sections.get('error', 'unknown error')}",
            }

        report_dir = Path(__file__).resolve().parent.parent / "output" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)

        if output_path:
            report_path = Path(output_path)
            if not report_path.is_absolute():
                report_path = report_dir / output_path
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = report_dir / f"regression_report_{dut_name}_{stamp}.pdf"

        report_path.parent.mkdir(parents=True, exist_ok=True)

        c = canvas.Canvas(str(report_path), pagesize=A4)
        width, height = A4
        left = 18 * mm
        right = width - 18 * mm
        y = height - 18 * mm
        line_h = 5.2 * mm

        def new_page():
            nonlocal y
            c.showPage()
            y = height - 18 * mm

        def write_line(text: str, font="Helvetica", size=10, gap=1.0):
            nonlocal y
            if y < 18 * mm:
                new_page()
            c.setFont(font, size)
            c.drawString(left, y, text)
            y -= line_h * gap

        def write_wrapped(text: str, font="Helvetica", size=10):
            nonlocal y
            if not text:
                write_line("")
                return
            c.setFont(font, size)
            words = str(text).split()
            line = ""
            for w in words:
                trial = (line + " " + w).strip()
                if c.stringWidth(trial, font, size) <= (right - left):
                    line = trial
                else:
                    write_line(line, font=font, size=size)
                    line = w
            if line:
                write_line(line, font=font, size=size)

        generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mode = str(selection.get("mode", selection_mode)).upper()

        # Header
        write_line("Coverage-Driven Regression Manager Agent Report", font="Helvetica-Bold", size=15, gap=1.2)
        write_line(f"Generated: {generated}", size=9)
        write_line(f"DUT: {dut_name}", size=9)
        write_line(f"Data Source: {selection.get('csv_path', cached.get('csv_path', csv_path))}", size=9)
        write_line(f"Selection Mode: {mode}", size=9)
        write_line("", size=9)

        # Evidence-backed metrics block
        write_line("1. Selection Outcomes", font="Helvetica-Bold", size=12, gap=1.1)
        write_wrapped(f"- Tests selected: {selection.get('tests_selected', summary.get('n_selected', 0))}")
        write_wrapped(f"- Total tests available: {selection.get('total_tests_available', len(df))}")
        write_wrapped(f"- State coverage: {selection.get('state_coverage_pct', summary.get('state_coverage_pct', 0))}%")
        write_wrapped(f"- States covered: {selection.get('states_covered', summary.get('n_states_covered', 0))}/{selection.get('states_total', summary.get('n_universe', 0))}")
        write_wrapped(f"- Result mix (selected): FAIL={selection.get('fail_cases', summary.get('n_fail_cases', 0))}, PASS={selection.get('pass_cases', summary.get('n_pass_cases', 0))}, RESET={selection.get('reset_cases', summary.get('n_reset_cases', 0))}")
        write_wrapped(f"- Runtime cost (selected): {selection.get('total_runtime_cost', summary.get('total_runtime', 0))}")
        if selection.get("objective") is not None:
            write_wrapped(f"- Meta objective score: {selection.get('objective')}")
        write_line("")

        # LLM-authored analysis sections
        write_line("2. Executive Summary", font="Helvetica-Bold", size=12, gap=1.1)
        write_wrapped(llm_sections.get("executive_summary", ""))
        write_line("")

        write_line("3. Technical Domain Analysis", font="Helvetica-Bold", size=12, gap=1.1)
        for item in llm_sections.get("technical_domain_analysis", []):
            write_wrapped(f"- {item}")
        write_line("")

        write_line("4. Selected Test Case Analysis", font="Helvetica-Bold", size=12, gap=1.1)
        case_items = llm_sections.get("selected_test_case_analysis", [])
        if case_items:
            for item in case_items:
                write_wrapped(f"- file_row {item.get('file_row')}: {item.get('analysis')}")
        else:
            write_wrapped("- LLM did not return per-row analysis entries.")
        write_line("")

        write_line("5. Overall Relevant Information", font="Helvetica-Bold", size=12, gap=1.1)
        for item in llm_sections.get("overall_relevant_information", []):
            write_wrapped(f"- {item}")
        write_line("")

        write_line("6. Recommendations", font="Helvetica-Bold", size=12, gap=1.1)
        for item in llm_sections.get("recommendations", []):
            write_wrapped(f"- {item}")
        write_line("")

        write_line("7. Risks and Limitations", font="Helvetica-Bold", size=12, gap=1.1)
        for item in llm_sections.get("risks_and_limitations", []):
            write_wrapped(f"- {item}")
        write_line("")

        # Deliverables and traceability
        write_line("8. Implementation Deliverables", font="Helvetica-Bold", size=12, gap=1.1)
        for d in [
            "Interactive terminal agent for regression analysis and tool invocation.",
            "Deterministic selection engines: greedy set-cover, top-k, and budgeted.",
            "Hybrid meta-selection workflow with deterministic verification.",
            "Benchmark and summary utilities for reproducible evaluation.",
            "Structured outputs for governance: selected_rows, coverage, runtime, and missing states.",
            f"LLM-authored technical analysis generated via model: {llm_sections.get('model', 'unknown')}.",
        ]:
            write_wrapped(f"- {d}")

        c.save()

        return {
            "success": True,
            "dut_name": dut_name,
            "selection_mode": mode.lower(),
            "pdf_path": str(report_path),
            "tests_selected": int(selection.get("tests_selected", summary.get("n_selected", 0))),
            "state_coverage_pct": float(selection.get("state_coverage_pct", summary.get("state_coverage_pct", 0))),
            "llm_model": llm_sections.get("model"),
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def _select_rows(df: pd.DataFrame, rows: List[int]) -> pd.DataFrame:
    """Build a selection DataFrame from a list of file_row values."""
    if "file_row" not in df.columns or not rows:
        return df.iloc[0:0].copy()

    wanted = {int(r) for r in rows}
    selected = df[df["file_row"].isin(wanted)].copy()
    if selected.empty:
        return selected

    # De-duplicate by file_row and keep highest-priority representative
    if "priority_score_final" in selected.columns:
        selected = selected.sort_values("priority_score_final", ascending=False)
    selected = selected.drop_duplicates(subset=["file_row"])
    return selected


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from model text output."""
    if not text:
        return None

    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    # Common fallback when model wraps JSON in markdown code fences
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _build_llm_candidate_pool(df: pd.DataFrame, max_pool_rows: int = 250) -> List[Dict[str, Any]]:
    """Build a compact, high-signal row pool for LLM candidate generation."""
    if "file_row" not in df.columns:
        return []

    work = df.copy()
    if "priority_score_final" not in work.columns:
        work["priority_score_final"] = 0.0
    if "runtime_cost" not in work.columns:
        work["runtime_cost"] = 0.0
    if "fail_rate_combo" not in work.columns:
        work["fail_rate_combo"] = 0.0
    if "is_critical" not in work.columns:
        work["is_critical"] = 0

    # Prioritize high-score rows while injecting critical/failing diversity.
    top = work.sort_values("priority_score_final", ascending=False).head(max_pool_rows)
    crit = work[work["is_critical"] == 1].sort_values("priority_score_final", ascending=False).head(max(20, max_pool_rows // 3))
    fail = work[work.get("result", "").astype(str).str.upper().eq("FAIL")].sort_values("priority_score_final", ascending=False).head(max(20, max_pool_rows // 3))

    pool = pd.concat([top, crit, fail], ignore_index=True)
    pool = pool.sort_values("priority_score_final", ascending=False)
    pool = pool.drop_duplicates(subset=["file_row"]).head(max_pool_rows)

    out: List[Dict[str, Any]] = []
    for _, r in pool.iterrows():
        out.append({
            "file_row": int(r["file_row"]),
            "priority": round(float(r.get("priority_score_final", 0.0)), 6),
            "result": str(r.get("result", "")),
            "fail_rate_combo": round(float(r.get("fail_rate_combo", 0.0)), 6),
            "is_critical": int(r.get("is_critical", 0)),
            "runtime_cost": round(float(r.get("runtime_cost", 0.0)), 6),
        })
    return out


def _generate_llm_candidate_sets(
    df: pd.DataFrame,
    *,
    target_size_hint: int,
    c_min: float,
    n_candidates: int = 3,
    max_pool_rows: int = 120,
    model: Optional[str] = None,
    timeout_sec: int = 45,
) -> Dict[str, Any]:
    """
    Generate candidate row sets from the LLM.

    Returns dict with keys: success, candidates, source_pool_size, error.
    """
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return {"success": False, "candidates": [], "error": "OPENROUTER_API_KEY not configured"}

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    model = model or os.getenv("OPENROUTER_MODEL", "qwen/qwen3-8b").strip()

    pool = _build_llm_candidate_pool(df, max_pool_rows=max_pool_rows)
    if not pool:
        return {"success": False, "candidates": [], "error": "No file_row pool available"}

    allowed_rows = {p["file_row"] for p in pool}
    target_size_hint = max(1, int(target_size_hint))
    n_candidates = max(1, int(n_candidates))

    system_prompt = (
        "You are generating candidate regression test row sets. "
        "Output ONLY valid JSON with this exact schema: "
        "{\"candidates\":[{\"name\":\"string\",\"rows\":[int,...]}, ...]}."
    )

    user_payload = {
        "task": "Propose diverse high-quality candidate row sets for hybrid selection.",
        "constraints": {
            "hard_min_coverage_ratio": c_min,
            "candidate_count": n_candidates,
            "target_size_hint": target_size_hint,
            "only_use_file_rows_from_pool": True,
            "return_json_only": True,
        },
        "objective": "maximize expected state/fail/critical capture while limiting redundancy and runtime",
        "pool": pool,
    }

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_sec,
            default_headers={
                "HTTP-Referer": "https://github.com/ust-regression-agent",
                "X-Title": "UST Regression Manager Agent",
            },
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
            temperature=0.2,
        )
        content = (resp.choices[0].message.content or "").strip()
        payload = _extract_json_object(content)
        if not payload or not isinstance(payload.get("candidates"), list):
            return {
                "success": False,
                "candidates": [],
                "source_pool_size": len(pool),
                "error": "LLM returned non-JSON or invalid schema",
            }

        cleaned: List[Dict[str, Any]] = []
        for idx, c in enumerate(payload.get("candidates", []), 1):
            if not isinstance(c, dict):
                continue
            name = str(c.get("name") or f"llm_auto_{idx}")
            rows_raw = c.get("rows", [])
            rows: List[int] = []
            seen = set()
            for r in rows_raw if isinstance(rows_raw, list) else []:
                try:
                    rr = int(r)
                except Exception:
                    continue
                if rr in allowed_rows and rr not in seen:
                    seen.add(rr)
                    rows.append(rr)
            if rows:
                cleaned.append({"name": name, "rows": rows})

        if not cleaned:
            return {
                "success": False,
                "candidates": [],
                "source_pool_size": len(pool),
                "error": "LLM produced no valid candidate rows from pool",
            }

        return {
            "success": True,
            "candidates": cleaned,
            "source_pool_size": len(pool),
            "model": model,
        }
    except Exception as e:
        return {
            "success": False,
            "candidates": [],
            "source_pool_size": len(pool),
            "error": str(e),
        }


def run_hybrid_meta_selection(
    csv_path: str,
    dut_name: str = "auto",
    target_coverage: float = 1.0,
    k: int = 20,
    time_budget: float = 0.5,
    c_min: float = 1.0,
    llm_candidate_sets: Optional[List[Dict[str, Any]]] = None,
    llm_auto_generate: bool = True,
    llm_num_candidates: int = 3,
    llm_pool_rows: int = 120,
    llm_timeout_sec: int = 45,
    llm_model: Optional[str] = None,
    weights: Optional[Dict[str, float]] = None,
) -> dict:
    """
    Hybrid architecture meta-selection.

    1) Deterministic candidates from engine: greedy/top_k/budgeted
    2) LLM-proposed candidate sets (row lists)
    3) Deterministic verifier + objective under hard constraints
    4) Winner selection; includes intersection candidate (greedy ∩ best LLM)
    """
    try:
        if dut_name == "auto":
            dut_name = _detect_dut_name(csv_path)

        cached = _get_or_load_df(csv_path, dut_name)
        df = cached["df"]

        # Step 1: deterministic engine candidates
        cand_engine: Dict[str, pd.DataFrame] = {
            "engine_greedy": greedy_coverage_selection(df, target_coverage=target_coverage),
            "engine_top_k": select_top_k(df, k=k),
            "engine_budgeted": budgeted_selection(df, time_budget=time_budget),
        }

        # Step 2: LLM candidate sets (row IDs)
        cand_llm: Dict[str, pd.DataFrame] = {}
        llm_sets: List[Dict[str, Any]] = list(llm_candidate_sets or [])
        llm_generation: Dict[str, Any] = {
            "used": False,
            "source": "manual" if llm_sets else "none",
            "success": None,
            "error": None,
            "generated_count": 0,
        }

        if llm_auto_generate and not llm_sets:
            target_hint = len(cand_engine["engine_greedy"]) if len(cand_engine["engine_greedy"]) > 0 else max(1, k // 2)
            gen = _generate_llm_candidate_sets(
                df,
                target_size_hint=target_hint,
                c_min=c_min,
                n_candidates=llm_num_candidates,
                max_pool_rows=llm_pool_rows,
                model=llm_model,
                timeout_sec=llm_timeout_sec,
            )
            llm_generation = {
                "used": True,
                "source": "auto",
                "success": bool(gen.get("success")),
                "error": gen.get("error"),
                "generated_count": len(gen.get("candidates", [])),
                "model": gen.get("model"),
                "source_pool_size": gen.get("source_pool_size"),
            }
            llm_sets = list(gen.get("candidates", [])) if gen.get("success") else []

        for idx, item in enumerate(llm_sets, 1):
            rows = item.get("rows", []) if isinstance(item, dict) else []
            name = item.get("name", f"llm_{idx}") if isinstance(item, dict) else f"llm_{idx}"
            sel = _select_rows(df, rows)
            if not sel.empty:
                cand_llm[name] = sel

        # Step 3: optional intersection candidate (engine_greedy ∩ best_llm_by_raw_coverage)
        all_candidates: Dict[str, pd.DataFrame] = {**cand_engine, **cand_llm}
        if cand_llm:
            # Pick LLM candidate with max state coverage as the intersection partner
            llm_rank = rank_candidate_sets(cand_llm, df, c_min=0.0)
            best_llm = llm_rank.get("best") or (llm_rank.get("ranked") or [None])[0]
            if best_llm:
                llm_name = best_llm["candidate"]
                llm_rows = set(cand_llm[llm_name]["file_row"].tolist()) if "file_row" in cand_llm[llm_name].columns else set()
                greedy_rows = set(cand_engine["engine_greedy"]["file_row"].tolist()) if "file_row" in cand_engine["engine_greedy"].columns else set()
                inter_rows = sorted(greedy_rows & llm_rows)
                inter_sel = _select_rows(df, inter_rows)
                if not inter_sel.empty:
                    all_candidates["hybrid_intersection"] = inter_sel

        # Step 4: deterministic verification + meta decision
        decision = rank_candidate_sets(all_candidates, df, c_min=c_min, weights=weights)
        best = decision.get("best")
        if not best:
            return {
                "success": False,
                "error": "No feasible candidate satisfied hard constraints.",
                "hard_constraint": decision.get("hard_constraint"),
                "ranked": decision.get("ranked", []),
            }

        winner_name = best["candidate"]
        winner_df = all_candidates[winner_name]
        winner_summary = summarize_selection(winner_df, df)
        winner_rows = winner_df["file_row"].tolist() if "file_row" in winner_df.columns else []

        # cache winner as current selection
        _store_selection(cached, winner_df, winner_summary)

        return {
            "success": True,
            "dut_name": dut_name,
            "mode": "hybrid_meta",
            "csv_path": cached["csv_path"],
            "winner": winner_name,
            "objective": best["objective"],
            "metrics": best["metrics"],
            "hard_constraint": decision.get("hard_constraint"),
            "weights": decision.get("weights"),
            "tests_selected": winner_summary.get("n_selected", len(winner_df)),
            "total_tests_available": len(df),
            "state_coverage_pct": winner_summary.get("state_coverage_pct", 0),
            "states_covered": winner_summary.get("n_states_covered", 0),
            "states_total": winner_summary.get("n_universe", 0),
            "fail_cases": winner_summary.get("n_fail_cases", 0),
            "pass_cases": winner_summary.get("n_pass_cases", 0),
            "reset_cases": winner_summary.get("n_reset_cases", 0),
            "total_runtime_cost": winner_summary.get("total_runtime", 0),
            "critical_combos_hit": winner_summary.get("critical_combos_hit", 0),
            "critical_combos_total": winner_summary.get("critical_combos_total", 0),
            "missing_states": winner_summary.get("missing_states", []),
            "selected_rows": winner_rows,
            "candidate_count": len(all_candidates),
            "ranked": decision.get("ranked", []),
            "llm_candidates_received": len(llm_sets),
            "llm_generation": llm_generation,
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


# =============================================================================
# TOOL DEFINITIONS (for LLM)
# =============================================================================

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "run_greedy_coverage_selection",
            "description": (
                "Run greedy set-cover test selection. Selects the MINIMUM number of tests "
                "that cover ALL functional states. Best for regression signoff. "
                "Use this when the engineer wants optimal, complete coverage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "target_coverage": {
                        "type": "number",
                        "description": "Target coverage fraction (0.0-1.0). Default 1.0 = 100%.",
                        "default": 1.0
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_top_k_selection",
            "description": (
                "Select the top K highest-priority tests. Use when a fixed number of tests "
                "is required. Does NOT guarantee full coverage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of tests to select.",
                        "default": 20
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_budgeted_selection",
            "description": (
                "Select tests within a runtime budget. Best when time is the constraint. "
                "Maximizes priority score per unit time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "time_budget": {
                        "type": "number",
                        "description": "Time budget as a fraction of full-suite runtime (0.0-1.0, e.g. 0.2 = 20%).",
                        "default": 0.5
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_selection_summary",
            "description": (
                "Get a detailed summary of the last test selection. Shows coverage, "
                "result breakdown, runtime, and missing states."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_dataset_info",
            "description": (
                "Get information about the regression dataset: row count, columns, "
                "result distribution, coverage stats, etc. Use before running selection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_hybrid_meta_selection",
            "description": (
                "Run hybrid meta-selection: generate deterministic candidates from greedy/top_k/budgeted, "
                "optionally include LLM-proposed candidate sets (row IDs), evaluate all candidates with "
                "hard constraints and objective scoring, and return the best feasible set."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    },
                    "target_coverage": {
                        "type": "number",
                        "description": "Target coverage for engine greedy candidate (0.0-1.0).",
                        "default": 1.0
                    },
                    "k": {
                        "type": "integer",
                        "description": "Top-K value for engine top_k candidate.",
                        "default": 20
                    },
                    "time_budget": {
                        "type": "number",
                        "description": "Time budget for engine budgeted candidate, as a fraction of full-suite runtime (0.0-1.0).",
                        "default": 0.5
                    },
                    "c_min": {
                        "type": "number",
                        "description": "Hard minimum coverage ratio (0.0-1.0). Candidates below this are rejected.",
                        "default": 1.0
                    },
                    "llm_candidate_sets": {
                        "type": "array",
                        "description": "Optional LLM-proposed candidate sets. Each item should contain a name and file_row list.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string"
                                },
                                "rows": {
                                    "type": "array",
                                    "items": {"type": "integer"}
                                }
                            }
                        }
                    },
                    "llm_auto_generate": {
                        "type": "boolean",
                        "description": "If true and llm_candidate_sets is omitted, generate LLM candidate sets automatically.",
                        "default": True
                    },
                    "llm_num_candidates": {
                        "type": "integer",
                        "description": "Number of LLM candidate sets to generate when auto-generation is enabled.",
                        "default": 3
                    },
                    "llm_pool_rows": {
                        "type": "integer",
                        "description": "Maximum high-signal rows exposed to LLM during auto candidate generation.",
                        "default": 120
                    },
                    "llm_timeout_sec": {
                        "type": "integer",
                        "description": "LLM request timeout in seconds for auto candidate generation.",
                        "default": 45
                    },
                    "llm_model": {
                        "type": "string",
                        "description": "Optional OpenRouter model override for LLM candidate generation."
                    },
                    "weights": {
                        "type": "object",
                        "description": "Optional objective weights with keys: coverage, fail_capture, critical_capture, redundancy, runtime."
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_pdf_report",
            "description": (
                "Generate an LLM-authored PDF report grounded in selected-test evidence. "
                "Includes technical domain analysis, per-selected-test rationale, overall insights, "
                "recommendations, and risk/limitation notes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    },
                    "selection_mode": {
                        "type": "string",
                        "description": "Selection source for report: current|greedy|top_k|budgeted|hybrid_meta.",
                        "default": "current"
                    },
                    "target_coverage": {
                        "type": "number",
                        "description": "Target coverage for greedy mode.",
                        "default": 1.0
                    },
                    "k": {
                        "type": "integer",
                        "description": "K value for top_k mode.",
                        "default": 20
                    },
                    "time_budget": {
                        "type": "number",
                        "description": "Runtime budget for budgeted mode.",
                        "default": 0.5
                    },
                    "llm_model": {
                        "type": "string",
                        "description": "Optional OpenRouter model override for report authoring."
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional output PDF path. If omitted, file is written under output/reports."
                    }
                },
                "required": ["csv_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_selection_modes",
            "description": (
                "Compare all three selection modes (greedy, top_k, budgeted) on the same "
                "dataset. Returns a recommendation for which mode to use."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the simulation results CSV file."
                    },
                    "k": {
                        "type": "integer",
                        "description": "K value for top_k comparison.",
                        "default": 20
                    },
                    "time_budget": {
                        "type": "number",
                        "description": "Time budget for budgeted comparison.",
                        "default": 0.5
                    },
                    "dut_name": {
                        "type": "string",
                        "description": "Device under test name (auto-detected from filename if not specified).",
                        "default": "auto"
                    }
                },
                "required": ["csv_path"]
            }
        }
    }
]


# =============================================================================
# TOOL DISPATCHER
# =============================================================================

TOOL_FUNCTIONS = {
    "run_greedy_coverage_selection": run_greedy_coverage_selection,
    "run_top_k_selection": run_top_k_selection,
    "run_budgeted_selection": run_budgeted_selection,
    "run_hybrid_meta_selection": run_hybrid_meta_selection,
    "get_selection_summary": get_selection_summary,
    "get_dataset_info": get_dataset_info,
    "generate_pdf_report": generate_pdf_report,
    "compare_selection_modes": compare_selection_modes,
}

# v2 engine (regression_manager/): history-based, change-aware planning, triage and evaluation.
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from regression_manager.agent_tools import V2_TOOL_DEFINITIONS, V2_TOOL_FUNCTIONS
    TOOL_DEFINITIONS.extend(V2_TOOL_DEFINITIONS)
    TOOL_FUNCTIONS.update(V2_TOOL_FUNCTIONS)
except ImportError as _e:  # pragma: no cover - keep v1 usable if v2 deps are missing
    warnings.warn(f"regression_manager tools unavailable: {_e}")


def execute_tool(tool_name: str, arguments: dict) -> dict:
    """Execute a tool by name. Unknown argument names from the LLM are dropped."""
    import inspect

    if tool_name not in TOOL_FUNCTIONS:
        return {"success": False, "error": f"Unknown tool: {tool_name}"}

    fn = TOOL_FUNCTIONS[tool_name]
    params = inspect.signature(fn).parameters
    arguments = dict(arguments or {})
    ignored = sorted(k for k in arguments if k not in params)
    kwargs = {k: v for k, v in arguments.items() if k in params}
    try:
        result = fn(**kwargs)
    except Exception as e:  # e.g. missing required argument
        return {"success": False, "error": f"{type(e).__name__}: {e}"}
    if ignored and isinstance(result, dict):
        result["ignored_arguments"] = ignored
    return result


# =============================================================================
# CLI FORMATTERS
# =============================================================================

def _supports_ansi() -> bool:
    return os.getenv("TERM") not in (None, "", "dumb")


class _UI:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    GREY = "\033[90m"

    @classmethod
    def paint(cls, text: str, *codes: str) -> str:
        if not _supports_ansi() or not codes:
            return text
        return "".join(codes) + text + cls.RESET


def _terminal_width(default: int = 96) -> int:
    try:
        import shutil

        return max(72, min(140, shutil.get_terminal_size((default, 24)).columns))
    except Exception:
        return default


def _print_rule(char: str = "=", color: str = _UI.GREY):
    w = _terminal_width()
    print(_UI.paint(char * w, color))


def _box_line(text: str = "", color: str = _UI.GREY):
    w = _terminal_width()
    inner_w = max(10, w - 4)
    content = text[:inner_w]
    pad = " " * max(0, inner_w - len(content))
    print(_UI.paint(f"│ {content}{pad} │", color))


def _print_title(title: str, subtitle: Optional[str] = None):
    w = _terminal_width()
    print(_UI.paint("┌" + "─" * (w - 2) + "┐", _UI.GREY))
    dots = _UI.paint("●", _UI.RED) + " " + _UI.paint("●", _UI.YELLOW) + " " + _UI.paint("●", _UI.GREEN)
    _box_line(dots, _UI.GREY)
    print(_UI.paint("└" + "─" * (w - 2) + "┘", _UI.GREY))

    print(_UI.paint("┌" + "─" * (w - 2) + "┐", _UI.YELLOW))
    welcome = _UI.paint("* ", _UI.BOLD, _UI.YELLOW) + _UI.paint("Welcome to the ", _UI.DIM) + _UI.paint("Regression Manager Agent", _UI.BOLD, _UI.CYAN) + _UI.paint(" tool preview", _UI.DIM)
    _box_line(welcome, _UI.YELLOW)
    print(_UI.paint("└" + "─" * (w - 2) + "┘", _UI.YELLOW))

    print(_UI.paint("┌" + "─" * (w - 2) + "┐", _UI.CYAN))
    _box_line(_UI.paint("██████  ███████  ██████  ██████  ███████ ███████ ███████ ██  ██████  ███    ██", _UI.BOLD, _UI.MAGENTA), _UI.CYAN)
    _box_line(_UI.paint("██   ██ ██      ██       ██   ██ ██      ██      ██      ██ ██    ██ ████   ██", _UI.BOLD, _UI.MAGENTA), _UI.CYAN)
    _box_line(_UI.paint("██████  █████   ██   ███ ██████  █████   ███████ ███████ ██ ██    ██ ██ ██  ██", _UI.BOLD, _UI.MAGENTA), _UI.CYAN)
    _box_line(_UI.paint("██   ██ ██      ██    ██ ██   ██ ██           ██      ██ ██ ██    ██ ██  ██ ██", _UI.BOLD, _UI.MAGENTA), _UI.CYAN)
    _box_line(_UI.paint("██   ██ ███████  ██████  ██   ██ ███████ ███████ ███████ ██  ██████  ██   ████", _UI.BOLD, _UI.MAGENTA), _UI.CYAN)
    _box_line("", _UI.CYAN)
    _box_line(_UI.paint("MANAGER AGENT CLI", _UI.BOLD, _UI.CYAN), _UI.CYAN)
    if subtitle:
        _box_line(_UI.paint(subtitle, _UI.DIM), _UI.CYAN)
    print(_UI.paint("└" + "─" * (w - 2) + "┘", _UI.CYAN))


def _print_section(title: str):
    print()
    w = _terminal_width()
    print(_UI.paint("├" + "─" * (w - 2) + "┤", _UI.GREY))
    _box_line(_UI.paint(title, _UI.BOLD, _UI.YELLOW), _UI.GREY)
    print(_UI.paint("└" + "─" * (w - 2) + "┘", _UI.GREY))


def _fmt_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _print_kv_rows(rows: List[tuple]):
    if not rows:
        return
    key_w = max(len(k) for k, _ in rows)
    for k, v in rows:
        val_color = _UI.CYAN
        if any(x in k for x in ["coverage", "pass", "success"]):
            val_color = _UI.GREEN
        elif any(x in k for x in ["fail", "error", "missing"]):
            val_color = _UI.RED
        elif any(x in k for x in ["runtime", "budget"]):
            val_color = _UI.YELLOW
        print(
            "  "
            + _UI.paint(k.ljust(key_w), _UI.BOLD, _UI.BLUE)
            + _UI.paint(" : ", _UI.GREY)
            + _UI.paint(_fmt_value(v), _UI.BOLD, val_color)
        )


def _print_status(result: Dict[str, Any]):
    ok = bool(result.get("success"))
    tag = "SUCCESS" if ok else "FAILED"
    color = _UI.GREEN if ok else _UI.RED
    icon = "OK" if ok else "XX"
    print(_UI.paint(f"[{icon}] {tag}", _UI.BOLD, color))
    if not ok:
        print(_UI.paint(f"Error: {result.get('error', 'unknown error')}", _UI.BOLD, _UI.RED))


def _print_highlights(result: Dict[str, Any]):
    rows: List[tuple] = []
    for k in [
        "dut_name",
        "mode",
        "winner",
        "tests_selected",
        "total_tests_available",
        "state_coverage_pct",
        "states_covered",
        "states_total",
        "fail_cases",
        "pass_cases",
        "reset_cases",
        "total_runtime_cost",
        "objective",
        "candidate_count",
        "llm_candidates_received",
        "recommendation",
        "reason",
        "pdf_path",
        "llm_model",
    ]:
        if k in result:
            rows.append((k, result[k]))

    if rows:
        print(_UI.paint("Highlights", _UI.BOLD, _UI.MAGENTA))
        _print_kv_rows(rows)


def _print_rows_preview(result: Dict[str, Any], max_items: int = 30):
    rows = result.get("selected_rows")
    if not isinstance(rows, list) or not rows:
        return
    preview = rows[:max_items]
    line = ", ".join(str(x) for x in preview)
    suffix = "" if len(rows) <= max_items else f" ... (+{len(rows) - max_items} more)"
    print()
    print(_UI.paint("Selected Rows", _UI.BOLD, _UI.MAGENTA))
    print(_UI.paint(f"  {line}{suffix}", _UI.BOLD, _UI.YELLOW))


def _print_ranked_candidates(result: Dict[str, Any]):
    ranked = result.get("ranked")
    if not isinstance(ranked, list) or not ranked:
        return

    print()
    print(_UI.paint("Ranked Candidates", _UI.BOLD, _UI.MAGENTA))
    headers = ["candidate", "feasible", "objective", "coverage_ratio", "n_selected"]
    rows: List[List[str]] = []
    for item in ranked:
        metrics = item.get("metrics") or {}
        rows.append([
            str(item.get("candidate", "?")),
            str(item.get("feasible", "?")),
            _fmt_value(item.get("objective")),
            _fmt_value(metrics.get("coverage_ratio")),
            _fmt_value(metrics.get("n_selected")),
        ])

    widths = [len(h) for h in headers]
    for r in rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], len(v))

    def fmt_row(vals: List[str]) -> str:
        return "  " + " | ".join(vals[i].ljust(widths[i]) for i in range(len(vals)))

    print(_UI.paint(fmt_row(headers), _UI.BOLD, _UI.BLUE))
    print(_UI.paint("  " + "-+-".join("-" * w for w in widths), _UI.GREY))
    for r in rows:
        row_color = _UI.GREEN if r[1].lower() == "true" else _UI.YELLOW
        print(_UI.paint(fmt_row(r), row_color))


def _print_payload(result: Dict[str, Any]):
    print()
    print(_UI.paint("Full Payload", _UI.BOLD, _UI.MAGENTA))
    print(json.dumps(result, indent=2, default=str))


def _print_engine_logs(log_text: str):
    if not log_text or not log_text.strip():
        return
    print()
    print(_UI.paint("Pipeline Analysis Logs", _UI.BOLD, _UI.MAGENTA))
    for line in log_text.strip().splitlines():
        print(_UI.paint("  | ", _UI.GREY) + _UI.paint(line, _UI.DIM))


def _render_cli_result(title: str, result: Dict[str, Any], logs: str = ""):
    _print_section(title)
    _print_engine_logs(logs)
    _print_status(result)
    _print_highlights(result)
    _print_rows_preview(result)
    _print_ranked_candidates(result)
    _print_payload(result)


def _run_cli_tool(tool_fn, *args, **kwargs):
    """Run tool while capturing verbose phase logs for clean CLI rendering."""
    from io import StringIO
    from contextlib import redirect_stdout, redirect_stderr

    out = StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        result = tool_fn(*args, **kwargs)
    return result, out.getvalue()


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == "__main__":
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "jk_flipflop.csv"

    _print_title(
        "Regression Manager Agent - Tool CLI",
        f"Dataset: {csv_path} | Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    )

    # Test 1: Dataset info
    result, logs = _run_cli_tool(get_dataset_info, csv_path)
    _render_cli_result("[1] get_dataset_info", result, logs)

    # Test 2: Greedy selection
    result, logs = _run_cli_tool(run_greedy_coverage_selection, csv_path)
    _render_cli_result("[2] run_greedy_coverage_selection", result, logs)

    # Test 3: Summary
    inferred_dut = _detect_dut_name(csv_path)
    result, logs = _run_cli_tool(get_selection_summary, inferred_dut)
    _render_cli_result("[3] get_selection_summary", result, logs)
    if result.get("success") and result.get("summary_text"):
        print()
        print(_UI.paint("Summary Text", _UI.BOLD, _UI.CYAN))
        print(result["summary_text"])

    # Test 4: Compare modes
    result, logs = _run_cli_tool(compare_selection_modes, csv_path)
    _render_cli_result("[4] compare_selection_modes", result, logs)

    # Test 5: Hybrid meta-selection (auto LLM candidates)
    result, logs = _run_cli_tool(
        run_hybrid_meta_selection,
        csv_path,
        llm_auto_generate=True,
        llm_num_candidates=1,
        llm_pool_rows=30,
        llm_timeout_sec=8,
    )
    _render_cli_result("[5] run_hybrid_meta_selection", result, logs)

    _print_rule("=")
    print(_UI.paint("CLI run complete.", _UI.BOLD, _UI.GREEN))
    _print_rule("=")
