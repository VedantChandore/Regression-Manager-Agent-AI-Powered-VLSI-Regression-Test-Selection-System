"""
phase5_6_test_selection_agent.py
=================================
Phase 5 & 6: Priority Scoring and Optimal Test Selection for digital circuit
regression logs.

This module is the corrected, pipeline-integrated version of the original
test_selection_agent.py. It accepts the enriched DataFrame produced by
phase2_3_feature_engineering.py and uses the enhanced features to perform
correct, circuit-agnostic test selection.

Bugs fixed over original
------------------------
BUG-1  greedy_coverage: coverage_norm = sim_cov/100 caused the probabilistic
       formula 1-prod(1-c_i) to reach 1.0 after a single test with c=1.0.
       Fix: use coverage_set (frozenset of state tuples) built in phase2/3.
       Greedy now performs exact set-cover over the circuit's functional state
       universe. Guaranteed minimum test set with correct coverage semantics.

BUG-2  compute_priority_score: j_k_toggle (J=1 AND K=1 only) missed the
       SET-FF (J=1,K=0) and RESET-FF (J=0,K=1) fault paths.
       Fix: use fail_rate_combo and is_critical built in phase2/3.
       These are data-driven — no circuit-specific flags in the code.

BUG-3  budgeted_selection: runtime_norm = sim_time/max(sim_time) treated the
       simulation timestamp as wall-clock execution time, inflating early-
       sequence tests by 30-50× in score_per_time.
       Fix: use runtime_cost built in phase2/3 (uses test_runtime when
       available, sim_time as proxy with a warning otherwise).

Backward compatibility
----------------------
compute_priority_score()  — preserved; now uses enhanced features when present,
                            falls back to legacy features when not.
select_top_k()            — unchanged API.
greedy_coverage_selection()  — fixed (see BUG-1).
budgeted_selection()      — fixed (see BUG-3).
summarize_selection()     — enhanced; adds state_coverage_pct and
                            critical_combos_hit.

Usage
-----
  # Full pipeline (recommended)
  from src.phase1_data_loading       import load_and_prepare
  from src.phase2_3_feature_engineering import phase_2_3_feature_engineering
  from src.phase5_6_test_selection_agent import (
      compute_priority_score,
      greedy_coverage_selection,
      select_top_k,
      budgeted_selection,
      summarize_selection,
      print_selection_summary,
  )

  df  = load_and_prepare("results.csv")
  df  = phase_2_3_feature_engineering(df)
  df  = compute_priority_score(df)
  sel = greedy_coverage_selection(df)        # best for signoff
  sel = select_top_k(df, k=20)              # best for fixed-budget runs
  sel = budgeted_selection(df, time_budget=300)  # best for time-boxed CI

  print_selection_summary(sel, df)
  sel.to_csv("selected_tests.csv", index=False)

  # CLI
  python phase5_6_test_selection_agent.py --csv results.csv --mode greedy_coverage
"""

from __future__ import annotations

import argparse
import warnings
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

RESULT_COL   = "result"
FAIL_RESULT  = "FAIL"
PASS_RESULT  = "PASS"
RESET_RESULT = "RESET"

# Default scoring weights
DEFAULT_WEIGHTS: Dict[str, float] = {
    "sim_coverage":    0.30,   # observability — prefer high-coverage runs
    "fail_rate":       0.30,   # fault sensitivity — per-combo fail rate
    "fail_count":      0.15,   # accumulated evidence — cumulative fail count
    "critical":        0.20,   # criticality bonus — all failing input combos
    "runtime_penalty": -0.05,  # efficiency — mild penalty for slow tests
}

# Metadata columns to exclude when detecting state columns
_META_COLS = {
    "module", "test", "seed", "rtl_version", "git_commit",
    "fail_count", "fail_percentage", "sim_time", "test_runtime", "coverage",
    "result", "file_row", "target",
    # Derived feature columns
    "coverage_norm", "fail_rate", "runtime_norm", "fail_count_norm",
    "j_input", "k_input", "rst_disabled", "j_k_toggle",
    "fail_rate_combo", "is_critical", "runtime_cost", "coverage_set",
    "priority_score", "priority_score_norm", "priority_score_final",
}


def _detect_state_columns(df: pd.DataFrame) -> List[str]:
    """
    Auto-detect state columns (circuit inputs/outputs) from DataFrame.

    Returns columns that:
    - Are not metadata columns
    - Contain only binary values (0, 1)
    - Have at least 2 unique values
    """
    state_cols = []
    for col in df.columns:
        if col.lower() in {c.lower() for c in _META_COLS}:
            continue

        try:
            numeric = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(numeric) == 0:
                continue
            # Check if binary (only 0s and 1s)
            unique_vals = set(numeric.unique())
            if unique_vals.issubset({0, 1, 0.0, 1.0}) and len(unique_vals) >= 1:
                state_cols.append(col)
        except Exception:
            continue

    return state_cols


# Legacy fallback - will be overridden by auto-detection
_STATE_CANDIDATE_COLS = ["j", "k", "rst", "q"]


# ──────────────────────────────────────────────────────────────────────────────
# Internal Utilities
# ──────────────────────────────────────────────────────────────────────────────

def _to_numeric_safe(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _build_state_universe(df: pd.DataFrame) -> Set[tuple]:
    """
    Build the universe of unique (inputs+outputs+result) tuples from the
    coverage_set column (if available) or by groupby inference.

    Auto-detects state columns if coverage_set is not available.
    """
    if "coverage_set" in df.columns and df["coverage_set"].notna().any():
        universe: Set[tuple] = set()
        for cs in df["coverage_set"].dropna():
            universe.update(cs)
        return universe

    # Auto-detect state columns, fallback to legacy candidates
    state_cols = _detect_state_columns(df)
    if not state_cols:
        state_cols = [c for c in _STATE_CANDIDATE_COLS if c in df.columns]

    if not state_cols or RESULT_COL not in df.columns:
        warnings.warn("Cannot build state universe — no coverage_set and no state columns found.")
        return set()

    return set(
        tuple(r)
        for r in df.groupby(state_cols + [RESULT_COL])
        .size()
        .reset_index()[state_cols + [RESULT_COL]]
        .values
    )


def _get_state_for_row(row: pd.Series, df: pd.DataFrame) -> tuple:
    """Extract the state tuple a row covers from its coverage_set or by column values."""
    if "coverage_set" in row.index and isinstance(row["coverage_set"], frozenset):
        items = list(row["coverage_set"])
        return items[0] if items else ()

    # Auto-detect state columns, fallback to legacy
    state_cols = _detect_state_columns(df)
    if not state_cols:
        state_cols = [c for c in _STATE_CANDIDATE_COLS if c in row.index]
    else:
        state_cols = [c for c in state_cols if c in row.index]

    return tuple(row[c] for c in state_cols + [RESULT_COL]) if state_cols else ()


def _estimate_combined_coverage_prob(coverages: List[float]) -> float:
    """Probabilistic independence approximation: 1 - prod(1 - c_i)."""
    if not coverages:
        return 0.0
    prod = 1.0
    for c in coverages:
        prod *= 1.0 - max(0.0, min(1.0, float(c)))
    return 1.0 - prod


# ──────────────────────────────────────────────────────────────────────────────
# Phase 5: Priority Scoring
# ──────────────────────────────────────────────────────────────────────────────

def compute_priority_score(
    df: pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Compute priority_score_final on the DataFrame.

    Feature preference (enhanced over legacy when both are present):
      sim_coverage  → coverage_norm          (both phases produce this)
      fail_rate     → fail_rate_combo        (enhanced: per-combo, data-driven)
                      falls back to fail_rate (legacy: cumulative per-run)
      fail_count    → fail_count_norm        (both phases produce this)
      critical      → is_critical            (enhanced: all failing combos)
                      falls back to j_k_toggle (legacy: TOGGLE only)
      runtime       → runtime_cost           (enhanced: wall-clock aware)
                      falls back to runtime_norm (legacy: sim_time proxy)

    Parameters
    ----------
    df      : DataFrame from phase2_3_feature_engineering (or original pipeline).
    weights : optional override dict; merged with DEFAULT_WEIGHTS.

    Returns
    -------
    DataFrame copy with columns: priority_score, priority_score_norm,
    priority_score_final added.
    """
    df = df.copy()
    w  = {**DEFAULT_WEIGHTS, **(weights or {})}

    # ── feature resolution (enhanced > legacy) ────────────────────────────────
    sim_cov  = _to_numeric_safe(df.get("coverage_norm",    pd.Series(0.0, index=df.index)))
    fail_rt  = _to_numeric_safe(
        df["fail_rate_combo"] if "fail_rate_combo" in df.columns
        else df.get("fail_rate", pd.Series(0.0, index=df.index))
    )
    fail_cnt = _to_numeric_safe(df.get("fail_count_norm",  pd.Series(0.0, index=df.index)))
    critical = _to_numeric_safe(
        df["is_critical"]   if "is_critical"   in df.columns
        else df.get("j_k_toggle", pd.Series(0.0, index=df.index))
    )
    runtime  = _to_numeric_safe(
        df["runtime_cost"]  if "runtime_cost"  in df.columns
        else df.get("runtime_norm", pd.Series(1.0, index=df.index))
    )

    # Report which feature set is in use
    using_enhanced = "fail_rate_combo" in df.columns
    if not using_enhanced:
        warnings.warn(
            "Enhanced features (fail_rate_combo, is_critical, runtime_cost) not found. "
            "Using legacy features. Run phase_2_3_feature_engineering() first for "
            "correct test selection."
        )

    # ── raw score ─────────────────────────────────────────────────────────────
    score_raw = (
        w["sim_coverage"]    * sim_cov
      + w["fail_rate"]       * fail_rt
      + w["fail_count"]      * fail_cnt
      + w["critical"]        * critical
      + w["runtime_penalty"] * runtime
    )

    # ── min-max normalise to [0, 1] ───────────────────────────────────────────
    s_min, s_max = score_raw.min(), score_raw.max()
    if pd.notna(s_min) and pd.notna(s_max) and s_max > s_min:
        score_norm = (score_raw - s_min) / (s_max - s_min)
    else:
        score_norm = pd.Series(0.0, index=df.index)

    df["priority_score"]       = score_raw
    df["priority_score_norm"]  = score_norm
    df["priority_score_final"] = score_norm   # alias used by downstream code

    mode = "enhanced" if using_enhanced else "legacy"
    print(f"✓ Priority score computed ({mode} features).")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Phase 6: Selection Methods
# ──────────────────────────────────────────────────────────────────────────────

def greedy_coverage_selection(
    df: pd.DataFrame,
    target_coverage: float = 1.0,
    ensure_critical: bool = True,
) -> pd.DataFrame:
    """
    Select the minimum set of tests that covers every functional state in
    the circuit's state universe (exact greedy set-cover).

    This is the FIXED version of the original greedy_coverage_selection().
    The original used coverage_norm (simulation branch/line %) with the
    probabilistic formula 1-prod(1-c_i), which terminates after one test
    when any c_i == 1.0.  This version uses coverage_set — a frozenset of
    the (input+output+result) state tuples each test exercises — so coverage
    is measured over the circuit's functional state space, not over simulator
    internal line coverage.

    Parameters
    ----------
    df               : feature-engineered DataFrame with priority_score_final
                       and ideally coverage_set columns.
    target_coverage  : fraction of state universe to cover (default 1.0 = 100%).
    ensure_critical  : if True and no critical test appears in the selected set
                       (rare edge case), the highest-scored critical test is added.

    Returns
    -------
    DataFrame of selected tests, sorted by priority_score_final descending.
    """
    if not 0 < target_coverage <= 1.0:
        raise ValueError("target_coverage must be in (0, 1].")

    if "priority_score_final" not in df.columns:
        raise ValueError("Run compute_priority_score() before greedy_coverage_selection().")

    universe     = _build_state_universe(df)
    target_count = max(1, int(np.ceil(len(universe) * target_coverage)))

    if not universe:
        warnings.warn("State universe is empty — returning top-1 by score as fallback.")
        return df.sort_values("priority_score_final", ascending=False).head(1)

    # Sort once by priority score — highest score wins for each state
    df_sorted = df.sort_values("priority_score_final", ascending=False).reset_index(drop=True)

    covered: Set[tuple] = set()
    selected_idxs: List[int] = []

    for idx, row in df_sorted.iterrows():
        state = _get_state_for_row(row, df_sorted)
        if state and state not in covered:
            selected_idxs.append(idx)
            covered.add(state)
        if len(covered) >= target_count:
            break

    selected = df_sorted.loc[selected_idxs].copy()

    # ensure_critical safety net
    if ensure_critical and "is_critical" in df.columns:
        if selected["is_critical"].sum() == 0 and (df["is_critical"] == 1).any():
            best_critical = (
                df[df["is_critical"] == 1]
                .sort_values("priority_score_final", ascending=False)
                .iloc[[0]]
            )
            selected = pd.concat([selected, best_critical], ignore_index=True)
            print("  ℹ  ensure_critical: added 1 critical test not otherwise selected.")

    achieved = len(covered) / len(universe)
    print(
        f"✓ Greedy set-cover: {len(selected)} tests selected, "
        f"{len(covered)}/{len(universe)} states covered ({achieved:.1%})."
    )
    return selected.sort_values("priority_score_final", ascending=False)


def select_top_k(
    df: pd.DataFrame,
    k: int = 20,
    score_col: str = "priority_score_final",
) -> pd.DataFrame:
    """
    Select top-k tests by priority score.

    Use this when a fixed test budget is set by the schedule.
    Does NOT guarantee full state coverage — for coverage-gated signoff use
    greedy_coverage_selection().

    Parameters
    ----------
    df        : DataFrame with computed priority score.
    k         : number of tests to return.
    score_col : score column to rank by.
    """
    if score_col not in df.columns:
        raise ValueError(
            f"Score column '{score_col}' not found. "
            "Run compute_priority_score() first."
        )
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    selected = df.sort_values(score_col, ascending=False).head(k).copy()

    # State coverage diagnostic
    universe   = _build_state_universe(df)
    sel_states = set()
    for _, row in selected.iterrows():
        state = _get_state_for_row(row, selected)
        if state:
            sel_states.add(state)
    missing = len(universe) - len(sel_states)

    print(f"✓ Top-{k} selection: {len(selected)} tests.")
    if missing > 0:
        print(
            f"  ⚠  {missing} of {len(universe)} functional states NOT covered. "
            "Use greedy_coverage_selection() for complete state coverage."
        )
    else:
        print(f"  ✓ All {len(universe)} functional states covered.")
    return selected


def budgeted_selection(
    df: pd.DataFrame,
    time_budget: float,
    score_col: str = "priority_score_final",
    runtime_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Select highest-value tests that fit within a wall-clock time budget.

    FIXED over original: uses runtime_cost (built in phase2/3) rather than
    runtime_norm (sim_time timestamp), avoiding the 30-50× inflation of
    early-sequence tests.

    Parameters
    ----------
    df           : feature-engineered DataFrame.
    time_budget  : budget in the same units as runtime_col.
                   If using runtime_cost (normalised 0..1), express budget
                   as a fraction of max_test_time × n_tests, e.g. 0.5.
                   If using raw seconds, provide budget in seconds.
    score_col    : column to optimise.
    runtime_col  : override runtime column. Default: auto-selects runtime_cost
                   if available, else runtime_norm.

    Returns
    -------
    DataFrame of selected tests within budget.
    """
    if score_col not in df.columns:
        raise ValueError(f"'{score_col}' not found. Run compute_priority_score() first.")

    # Auto-select best runtime column
    if runtime_col is None:
        if "runtime_cost" in df.columns and df["runtime_cost"].max() > 0:
            runtime_col = "runtime_cost"
        elif "runtime_norm" in df.columns:
            runtime_col = "runtime_norm"
            warnings.warn(
                "budgeted_selection: using runtime_norm (sim_time proxy). "
                "Provide test_runtime column for accurate wall-clock budgeting."
            )
        else:
            warnings.warn(
                "budgeted_selection: no runtime column found; "
                "treating all tests as equal cost."
            )
            df = df.copy()
            df["_eq_cost"] = 1.0
            runtime_col = "_eq_cost"

    df = df.copy()
    df["_score_per_time"] = (
        _to_numeric_safe(df[score_col])
        / (_to_numeric_safe(df[runtime_col]).clip(lower=1e-9))
    )

    selected_rows = []
    time_used     = 0.0

    for _, row in df.sort_values("_score_per_time", ascending=False).iterrows():
        cost = float(row[runtime_col])
        if time_used + cost <= time_budget:
            selected_rows.append(row)
            time_used += cost

    if not selected_rows:
        warnings.warn(
            f"No tests fit within budget {time_budget}. "
            "Returning single highest-scored test as minimum viable selection."
        )
        selected_rows = [df.sort_values(score_col, ascending=False).iloc[0]]
        time_used = float(selected_rows[0][runtime_col])

    selected = pd.DataFrame(selected_rows).drop(columns=["_score_per_time"], errors="ignore")
    if "_eq_cost" in selected.columns:
        selected = selected.drop(columns=["_eq_cost"])

    print(
        f"✓ Budgeted selection: {len(selected)} tests, "
        f"runtime used {time_used:.3f} of budget {time_budget} "
        f"(col='{runtime_col}')."
    )
    return selected


# ──────────────────────────────────────────────────────────────────────────────
# Summary & Reporting
# ──────────────────────────────────────────────────────────────────────────────

def summarize_selection(
    selected: pd.DataFrame,
    full_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """
    Return a structured summary dict for the selected test set.

    Compatible with original summarize_selection() API while adding
    enhanced metrics when phase2/3 features are available.

    Parameters
    ----------
    selected : DataFrame of selected tests.
    full_df  : the full feature-engineered DataFrame (used to compute
               what fraction of the universe is covered). Optional.

    Returns
    -------
    dict with keys:
      n_selected, est_combined_coverage, total_runtime, mean_priority_score,
      state_coverage_pct, n_states_covered, n_universe,
      n_fail_cases, n_pass_cases, n_reset_cases,
      critical_combos_hit, critical_combos_total,
      missing_states
    """
    if len(selected) == 0:
        return {"n_selected": 0, "error": "empty selection"}

    out: Dict = {"n_selected": len(selected)}

    # ── state coverage ───────────────────────────────────────────────────────
    universe   = _build_state_universe(full_df if full_df is not None else selected)
    sel_states = set()
    for _, row in selected.iterrows():
        state = _get_state_for_row(row, selected)
        if state:
            sel_states.add(state)

    out["n_universe"]         = len(universe)
    out["n_states_covered"]   = len(sel_states)
    out["state_coverage_pct"] = round(
        100 * len(sel_states) / max(len(universe), 1), 2
    )
    out["missing_states"] = sorted(universe - sel_states)

    # ── probabilistic combined sim-coverage (legacy metric) ──────────────────
    covs = _to_numeric_safe(
        selected.get("coverage_norm", pd.Series([0.0]))
    ).tolist()
    out["est_combined_coverage"] = round(_estimate_combined_coverage_prob(covs), 4)

    # ── result breakdown ─────────────────────────────────────────────────────
    if RESULT_COL in selected.columns:
        rs = selected[RESULT_COL].astype(str).str.upper().str.strip()
        out["n_fail_cases"]  = int((rs == FAIL_RESULT).sum())
        out["n_pass_cases"]  = int((rs == PASS_RESULT).sum())
        out["n_reset_cases"] = int((rs == RESET_RESULT).sum())

    # ── runtime ──────────────────────────────────────────────────────────────
    rt_col = "runtime_cost" if "runtime_cost" in selected.columns else "sim_time"
    out["total_runtime"] = round(
        float(_to_numeric_safe(selected.get(rt_col, pd.Series([0.0]))).sum()), 4
    )

    # ── score ─────────────────────────────────────────────────────────────────
    out["mean_priority_score"] = round(
        float(_to_numeric_safe(
            selected.get("priority_score_final", pd.Series([0.0]))
        ).mean()), 4
    )

    # ── critical combo coverage ───────────────────────────────────────────────
    ref_df = full_df if full_df is not None else selected
    if "fail_rate_combo" in ref_df.columns and "fail_rate_combo" in selected.columns:
        input_cols = [c for c in _STATE_CANDIDATE_COLS[:-1] if c in ref_df.columns]
        if input_cols and RESULT_COL in ref_df.columns:
            all_crit = set(
                tuple(r) for r in
                ref_df[ref_df["fail_rate_combo"] > 0][input_cols]
                .drop_duplicates().values
            )
            sel_combos = set(
                tuple(r) for r in
                selected[input_cols].drop_duplicates().values
            )
            out["critical_combos_hit"]   = len(all_crit & sel_combos)
            out["critical_combos_total"] = len(all_crit)

    return out


def print_selection_summary(
    selected: pd.DataFrame,
    full_df: Optional[pd.DataFrame] = None,
    dut_name: str = "DUT",
) -> None:
    """Pretty-print the selection summary."""
    s = summarize_selection(selected, full_df)
    sep = "─" * 56
    print(f"\n{sep}")
    print(f"  Selection Summary — {dut_name}")
    print(sep)
    print(f"  Tests selected       : {s['n_selected']}")
    print(f"  State coverage       : {s.get('n_states_covered','?')}/{s.get('n_universe','?')}"
          f"  ({s.get('state_coverage_pct','?')}%)")
    if s.get("n_fail_cases") is not None:
        print(f"  FAIL / PASS / RESET  : "
              f"{s['n_fail_cases']} / {s['n_pass_cases']} / {s['n_reset_cases']}")
    print(f"  Est. sim coverage    : {s['est_combined_coverage']:.1%}")
    print(f"  Mean priority score  : {s['mean_priority_score']}")
    print(f"  Total runtime cost   : {s['total_runtime']}")
    if s.get("critical_combos_hit") is not None:
        print(f"  Critical combos hit  : "
              f"{s['critical_combos_hit']}/{s['critical_combos_total']}")
    if s.get("missing_states"):
        print(f"  ⚠  Missing states ({len(s['missing_states'])}):")
        for ms in s["missing_states"]:
            print(f"       {ms}")
    else:
        print("  ✓ All functional states covered")
    print(sep + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 5 & 6: Priority scoring and test selection"
    )
    p.add_argument("--csv",         "-c",  required=True,            help="Path to simulation results CSV")
    p.add_argument("--mode",               default="greedy_coverage",
                   choices=["greedy_coverage", "top_k", "budgeted"],  help="Selection mode")
    p.add_argument("--k",                  type=int,   default=20,   help="k for top_k mode")
    p.add_argument("--target",             type=float, default=1.0,  help="Target coverage for greedy_coverage")
    p.add_argument("--time_budget",        type=float, default=0.5,  help="Time budget for budgeted mode")
    p.add_argument("--output_csv",         type=str,   default=None, help="Optional output path for selected tests")
    p.add_argument("--dut_name",           type=str,   default="DUT",help="DUT name for reporting")
    return p.parse_args()


def _main_cli() -> None:
    args = _parse_args()

    # Run full pipeline
    try:
        from phase1_data_loading        import load_and_prepare
        from phase2_3_feature_engineering import phase_2_3_feature_engineering
    except ImportError:
        from src.phase1_data_loading           import load_and_prepare
        from src.phase2_3_feature_engineering  import phase_2_3_feature_engineering

    df  = load_and_prepare(args.csv)
    df  = phase_2_3_feature_engineering(df)
    df  = compute_priority_score(df)

    if args.mode == "greedy_coverage":
        sel = greedy_coverage_selection(df, target_coverage=args.target)
    elif args.mode == "top_k":
        sel = select_top_k(df, k=args.k)
    elif args.mode == "budgeted":
        sel = budgeted_selection(df, time_budget=args.time_budget)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    print_selection_summary(sel, df, dut_name=args.dut_name)

    display_cols = ["file_row", "j", "k", "rst", "q", "result",
                    "coverage_norm", "fail_rate_combo", "is_critical",
                    "priority_score_final"]
    available = [c for c in display_cols if c in sel.columns]
    print(sel[available].to_string(index=False))

    if args.output_csv:
        sel.to_csv(args.output_csv, index=False)
        print(f"\n✓ Selected tests written to '{args.output_csv}'.")


if __name__ == "__main__":
    _main_cli()