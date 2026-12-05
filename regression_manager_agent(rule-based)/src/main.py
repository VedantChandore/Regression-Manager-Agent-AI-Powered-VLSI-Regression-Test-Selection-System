"""
main.py
=======
Pipeline entry-point: Phase 1 → Phase 2/3 → Phase 5/6

Wires the three pipeline phases together in the correct order and demonstrates
all three selection modes. The default (and recommended for signoff) is
greedy_coverage_selection() which guarantees every functional state in the
circuit's universe is covered by the selected test set.

Usage
-----
  # From project root
  python main.py

  # With explicit CSV path
  python main.py --data-path path/to/results.csv

  # Change selection mode
  python main.py --mode top_k --k 20
  python main.py --mode budgeted --time_budget 0.6

  # Save selected tests to CSV
  python main.py --output-csv selected_tests.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── import from src/ or current directory depending on invocation context ────
try:
    from src.phase1_data_loading           import load_and_prepare
    from src.phase2_3_feature_engineering  import phase_2_3_feature_engineering
    from src.phase5_6_test_selection_agent import (
        compute_priority_score,
        greedy_coverage_selection,
        select_top_k,
        budgeted_selection,
        summarize_selection,
        print_selection_summary,
    )
except ImportError:
    # Running from inside src/
    from phase1_data_loading           import load_and_prepare
    from phase2_3_feature_engineering  import phase_2_3_feature_engineering
    from phase5_6_test_selection_agent import (
        compute_priority_score,
        greedy_coverage_selection,
        select_top_k,
        budgeted_selection,
        summarize_selection,
        print_selection_summary,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _default_data_path() -> Path:
    """Resolve jk_flipflop.csv relative to project root data folder."""
    return Path(__file__).resolve().parent.parent.parent / "data" / "jk_flipflop.csv"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="JK Flip-Flop regression test selection pipeline"
    )
    p.add_argument(
        "--data-path", "-d",
        default=str(_default_data_path()),
        help="Path to simulation results CSV",
    )
    p.add_argument(
        "--mode",
        default="greedy_coverage",
        choices=["greedy_coverage", "top_k", "budgeted"],
        help=(
            "Selection mode. "
            "greedy_coverage (default): minimum set covering all functional states — "
            "use for signoff. "
            "top_k: highest-scored k tests. "
            "budgeted: best tests within a time budget."
        ),
    )
    p.add_argument(
        "--k",
        type=int, default=20,
        help="Number of tests for top_k mode (default: 20)",
    )
    p.add_argument(
        "--target",
        type=float, default=1.0,
        help="Target state coverage fraction for greedy_coverage (default: 1.0 = 100%%)",
    )
    p.add_argument(
        "--time-budget",
        type=float, default=0.6,
        help="Time budget for budgeted mode, as a fraction of full-suite runtime (default: 0.6)",
    )
    p.add_argument(
        "--output-csv",
        default=None,
        help="Optional path to write selected tests CSV",
    )
    p.add_argument(
        "--dut-name",
        default=None,
        help="Device Under Test name for reports (default: derived from the CSV filename)",
    )
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    if not args.dut_name:
        args.dut_name = Path(args.data_path).stem

    # ── Phase 1: Load and explore ─────────────────────────────────────────────
    df = load_and_prepare(args.data_path)

    # ── Phase 2 & 3: Feature engineering ─────────────────────────────────────
    # Input and output columns are inferred automatically from the data.
    # Pass them explicitly for non-standard circuits:
    #   df = phase_2_3_feature_engineering(
    #       df, input_cols=["a","b","cin"], output_cols=["sum","cout"]
    #   )
    df = phase_2_3_feature_engineering(df)

    # ── Phase 5: Priority scoring ─────────────────────────────────────────────
    # Uses fail_rate_combo and is_critical (enhanced, data-driven) when available.
    # Falls back to fail_rate and j_k_toggle (legacy) for backward compatibility.
    df = compute_priority_score(df)

    # ── Phase 6: Test selection ───────────────────────────────────────────────
    mode = args.mode

    if mode == "greedy_coverage":
        # RECOMMENDED for regression signoff.
        # Guarantees every (inputs+outputs+result) state in the dataset is covered
        # by at least one selected test. Produces the smallest correct test set.
        selected = greedy_coverage_selection(df, target_coverage=args.target)

    elif mode == "top_k":
        # Use when the number of tests is fixed by the schedule.
        # Does NOT guarantee full state coverage — the summary will flag missing states.
        selected = select_top_k(df, k=args.k)

    elif mode == "budgeted":
        # Use when total wall-clock runtime is the constraint.
        # Selects highest score-per-time-unit tests within the budget.
        selected = budgeted_selection(df, time_budget=args.time_budget)

    else:
        print(f"✗ Unknown mode: {mode}")
        sys.exit(1)

    # ── Reporting ─────────────────────────────────────────────────────────────
    print_selection_summary(selected, full_df=df, dut_name=args.dut_name)

    # Display selected tests table
    display_cols = [
        "file_row", "state_key", "result",
        "coverage_norm", "fail_rate_combo", "is_critical",
        "priority_score_final",
    ]
    available = [c for c in display_cols if c in selected.columns]
    print("Selected Tests:")
    print(selected[available].to_string(index=False))

    # ── Output ────────────────────────────────────────────────────────────────
    if args.output_csv:
        # Drop non-serialisable coverage_set column before writing CSV
        out = selected.drop(columns=["coverage_set"], errors="ignore")
        out.to_csv(args.output_csv, index=False)
        print(f"\n✓ Selected tests written to '{args.output_csv}'.")


if __name__ == "__main__":
    main()