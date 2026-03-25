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
from typing import Optional
from pathlib import Path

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
    )


# Global cache: stores processed DataFrames and selections between tool calls
_cache = {}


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

        # Cache selection
        cached["selection"] = selected
        cached["summary"] = summary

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

        cached["selection"] = selected
        cached["summary"] = summary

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
        time_budget: Time budget (in runtime_cost units)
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

        cached["selection"] = selected
        cached["summary"] = summary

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
    # Find cached entry for this DUT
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
                        "description": "Time budget in runtime_cost units (0.0-1.0 scale).",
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
    "get_selection_summary": get_selection_summary,
    "get_dataset_info": get_dataset_info,
    "compare_selection_modes": compare_selection_modes,
}


def execute_tool(tool_name: str, arguments: dict) -> dict:
    """Execute a tool by name."""
    if tool_name not in TOOL_FUNCTIONS:
        return {"success": False, "error": f"Unknown tool: {tool_name}"}

    return TOOL_FUNCTIONS[tool_name](**arguments)


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == "__main__":
    import sys

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "jk_flipflop.csv"

    print("=" * 60)
    print("TESTING TOOLS")
    print("=" * 60)

    # Test 1: Dataset info
    print("\n[1] get_dataset_info")
    result = get_dataset_info(csv_path)
    print(json.dumps(result, indent=2, default=str))

    # Test 2: Greedy selection
    print("\n[2] run_greedy_coverage_selection")
    result = run_greedy_coverage_selection(csv_path)
    print(json.dumps(result, indent=2, default=str))

    # Test 3: Summary
    print("\n[3] get_selection_summary")
    result = get_selection_summary()
    if result["success"]:
        print(result["summary_text"])
    else:
        print(result)

    # Test 4: Compare modes
    print("\n[4] compare_selection_modes")
    result = compare_selection_modes(csv_path)
    print(json.dumps(result, indent=2, default=str))
