"""
phase1_data_loading.py
======================
Phase 1: Data Loading and Exploration for digital circuit regression logs.

Changes over original
---------------------
- Strips embedded header rows (artifact of some simulation log exporters where
  the column names appear as a data row mid-file, e.g. row 16 in the JK-FF CSV).
- Records file_row = the physical CSV line number of every row (header is
  line 1) so any selected test can be traced back to its exact CSV line.
  Embedded header rows are skipped without renumbering.
- validate_data() no longer calls sys.exit(); it returns False and lets the
  caller decide how to handle it (makes unit testing possible).
- compute_statistics() uses the cleaned df (header rows stripped) so counts
  and percentages are accurate.
- load_and_prepare() is the single entry-point for the pipeline; it returns
  the fully cleaned DataFrame.

Usage
-----
  # Pipeline entry-point (recommended)
  from src.phase1_data_loading import load_and_prepare
  df = load_and_prepare("path/to/results.csv")

  # Legacy compatibility
  from src.phase1_data_loading import phase_1_data_loading
  df = phase_1_data_loading("path/to/results.csv")

  # CLI
  python phase1_data_loading.py --data-path ../jk_flipflop.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# Minimal required columns - must have result and some coverage metric
MINIMAL_REQUIRED = ["result", "coverage"]

# Column name mappings for different circuits
COLUMN_ALIASES = {
    # Result column variations
    "pass_fail": "result",      # Half Adder, T Flip-Flop use pass_fail
    "pass/fail": "result",
    "status": "result",
    "Result": "result",         # Counter dataset uses Result (capital R)
    "PassFail": "result",       # Down Counter uses PassFail

    # Coverage column variations
    "Coverage_Percent": "coverage",  # Counter dataset uses Coverage_Percent
    "Coverage": "coverage",          # Down Counter uses Coverage (capital C)

    # Timing column variations
    "runtime": "sim_time",      # Half Adder, T Flip-Flop use runtime
    "time": "sim_time",         # Down Counter uses time (lowercase)
    "Time": "sim_time",         # Down Counter uses Time (capital T)
    "Run_Time_ns": "sim_time",  # Counter dataset uses Run_Time_ns
}

# Legacy required columns (for backward compatibility with JK FF)
LEGACY_REQUIRED_COLUMNS = [
    "module", "test", "seed",
    "j", "k", "rst",
    "result",
    "fail_count", "fail_percentage",
    "sim_time", "coverage",
]

NUMERIC_COLUMNS = [
    "fail_count", "fail_percentage", "sim_time",
    "test_runtime", "coverage", "j", "k", "rst", "q", "seed",
    "a", "b", "sum", "carry", "runtime",  # Half adder columns
]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def resolve_default_data_path() -> Path:
    """
    Resolve the default CSV path relative to this source file:
      project_root/
        ├── jk_flipflop.csv   <── default target
        └── src/
            └── phase1_data_loading.py
    """
    return Path(__file__).resolve().parent.parent / "jk_flipflop.csv"


def _strip_embedded_headers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove repeated header rows embedded mid-file.

    Some simulation log exporters repeat the header row mid-file (e.g. at the
    start of each seed block). These rows corrupt numeric coercion and inflate
    row counts. A row is treated as a header when at least half of its cells
    equal their own column name (case-insensitive). This must run BEFORE column
    aliasing, because the embedded rows carry the ORIGINAL names (e.g.
    'PassFail', 'Result') rather than the aliased ones.
    """
    if df.empty:
        return df
    cells = df.astype(str).apply(lambda s: s.str.strip().str.lower())
    names = pd.Series([str(c).strip().lower() for c in df.columns], index=df.columns)
    mask = cells.eq(names, axis=1).mean(axis=1) >= 0.5
    n_bad = int(mask.sum())
    if n_bad > 0:
        print(f"  ⚠  Stripped {n_bad} embedded header row(s) from data.")
        df = df[~mask].copy()
    return df


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce known numeric columns to float; leave non-parseable values as NaN."""
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Core Phase 1 Functions
# ──────────────────────────────────────────────────────────────────────────────

def load_test_data(file_path: str | Path) -> pd.DataFrame:
    """
    Load raw CSV.  Raises SystemExit on file-not-found or parse error.

    Returns a raw DataFrame with no cleaning applied — use load_and_prepare()
    for a fully cleaned frame.
    """
    p = Path(file_path)
    if not p.exists():
        print(f"✗ File not found: {p}")
        sys.exit(1)
    try:
        # Keep blank lines as all-NaN rows so the row index maps 1:1 to the
        # physical CSV line number (header = line 1, first data row = line 2).
        df = pd.read_csv(p, skip_blank_lines=False)
        df["file_row"] = df.index + 2
        df = df.dropna(how="all", subset=[c for c in df.columns if c != "file_row"])
        print(f"✓ Loaded {len(df)} rows from {p}")
        return df
    except Exception as exc:
        print(f"✗ Failed to read {p}: {exc}")
        sys.exit(1)


def _apply_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Apply column name aliases for cross-circuit compatibility."""
    df = df.copy()
    for alias, standard in COLUMN_ALIASES.items():
        if alias in df.columns and standard not in df.columns:
            df.rename(columns={alias: standard}, inplace=True)
    return df


def validate_data(df: pd.DataFrame, strict: bool = False) -> bool:
    """
    Validate required columns and basic numeric integrity.

    Args:
        df: DataFrame to validate
        strict: If True, require legacy JK FF columns. If False, only require minimal columns.

    Returns True when the frame is usable; False with printed diagnostics
    when it is not.  Does NOT call sys.exit() — the caller decides severity.
    """
    required = LEGACY_REQUIRED_COLUMNS if strict else MINIMAL_REQUIRED
    missing = [c for c in required if c not in df.columns]

    if missing:
        if strict:
            # Check if we can still work with minimal columns
            minimal_missing = [c for c in MINIMAL_REQUIRED if c not in df.columns]
            if not minimal_missing:
                print(f"⚠  Some legacy columns missing: {missing}")
                print("   Proceeding with auto-detection mode for other circuits.")
                return True
        print(f"✗ Missing required columns: {missing}")
        print("✗ Validation failed. Fix the CSV and retry.")
        return False

    for col in ["coverage", "sim_time"]:
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.notna().sum() == 0:
                print(f"✗ Column '{col}' has no valid numeric values after coercion.")
                return False

    print("✓ All required columns present and numeric coercion verified.")
    return True


def compute_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute dataset-level statistics.  Works on the *cleaned* df (after header
    stripping and numeric coercion) so counts are accurate.
    """
    n = len(df)
    stats: Dict[str, Any] = {
        "total_records": n,
        "total_columns": len(df.columns),
    }

    # Result distribution
    if "result" in df.columns:
        rs = df["result"].astype(str).str.upper().str.strip()
        stats["pass_count"]       = int((rs == "PASS").sum())
        stats["fail_count"]       = int((rs == "FAIL").sum())
        stats["reset_count"]      = int((rs == "RESET").sum())
        stats["pass_percentage"]  = stats["pass_count"]  / n * 100 if n else 0.0
        stats["fail_percentage"]  = stats["fail_count"]  / n * 100 if n else 0.0
        stats["reset_percentage"] = stats["reset_count"] / n * 100 if n else 0.0
    else:
        for k in ("pass_count","fail_count","reset_count",
                  "pass_percentage","fail_percentage","reset_percentage"):
            stats[k] = 0

    # Coverage stats
    if "coverage" in df.columns:
        cov = pd.to_numeric(df["coverage"], errors="coerce").dropna()
        stats["coverage_min"]  = float(cov.min())  if len(cov) else None
        stats["coverage_max"]  = float(cov.max())  if len(cov) else None
        stats["coverage_mean"] = float(cov.mean()) if len(cov) else None
        stats["coverage_std"]  = float(cov.std(ddof=1)) if len(cov) > 1 else 0.0
    else:
        stats.update(coverage_min=None, coverage_max=None,
                     coverage_mean=None, coverage_std=None)

    # Simulation time stats
    if "sim_time" in df.columns:
        st = pd.to_numeric(df["sim_time"], errors="coerce").dropna()
        stats["sim_time_min"]  = float(st.min())  if len(st) else None
        stats["sim_time_max"]  = float(st.max())  if len(st) else None
        stats["sim_time_mean"] = float(st.mean()) if len(st) else None
    else:
        stats.update(sim_time_min=None, sim_time_max=None, sim_time_mean=None)

    # Unique metadata counts
    for col, key in [("seed","unique_seeds"), ("git_commit","unique_commits"),
                     ("rtl_version","unique_rtl_versions")]:
        stats[key] = int(df[col].nunique()) if col in df.columns else "N/A"

    # Input-combo distribution (circuit-specific insight)
    input_cols = [c for c in ["j","k","rst"] if c in df.columns]
    if input_cols and "result" in df.columns:
        combo_fail = (
            df[df["result"].str.upper().str.strip() == "FAIL"]
            .groupby(input_cols)["result"]
            .count()
            .rename("fail_count_combo")
        )
        combo_total = df.groupby(input_cols)["result"].count().rename("total")
        combo = pd.concat([combo_total, combo_fail], axis=1).fillna(0)
        combo["fail_rate"] = (combo["fail_count_combo"] / combo["total"]).round(4)
        stats["input_combo_fail_rates"] = combo["fail_rate"].to_dict()

    return stats


def print_statistics(stats: Dict[str, Any]) -> None:
    """Pretty-print the statistics dictionary."""
    print("\n" + "=" * 60)
    print("  DATASET STATISTICS")
    print("=" * 60)

    print(f"\n  Shape: {stats['total_records']} rows × {stats['total_columns']} columns")

    print("\n  Result Distribution:")
    print(f"    PASS  : {stats.get('pass_count',0):4d}  ({stats.get('pass_percentage',0):.2f}%)")
    print(f"    FAIL  : {stats.get('fail_count',0):4d}  ({stats.get('fail_percentage',0):.2f}%)")
    print(f"    RESET : {stats.get('reset_count',0):4d}  ({stats.get('reset_percentage',0):.2f}%)")

    if stats.get("coverage_mean") is not None:
        print("\n  Coverage (sim branch/line %):")
        print(f"    Min  : {stats['coverage_min']:7.2f}%")
        print(f"    Max  : {stats['coverage_max']:7.2f}%")
        print(f"    Mean : {stats['coverage_mean']:7.2f}%  ±{stats['coverage_std']:.2f}")

    if stats.get("sim_time_mean") is not None:
        print("\n  Simulation Time (ns):")
        print(f"    Min  : {stats['sim_time_min']:7.2f}")
        print(f"    Max  : {stats['sim_time_max']:7.2f}")
        print(f"    Mean : {stats['sim_time_mean']:7.2f}")

    print(f"\n  Seeds         : {stats['unique_seeds']}")
    print(f"  RTL versions  : {stats['unique_rtl_versions']}")
    print(f"  Git commits   : {stats['unique_commits']}")

    if "input_combo_fail_rates" in stats:
        print("\n  Input-combo fail rates (data-driven criticality):")
        for combo, rate in sorted(stats["input_combo_fail_rates"].items(),
                                  key=lambda x: -x[1]):
            flag = " ← CRITICAL" if rate > 0 else ""
            print(f"    {combo}: {rate:.2%}{flag}")

    print("=" * 60 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline Entry-Point
# ──────────────────────────────────────────────────────────────────────────────

def load_and_prepare(data_path: str | Path) -> pd.DataFrame:
    """
    Full Phase 1 pipeline: load → clean → validate → annotate → report.

    Steps
    -----
    1. Read CSV from disk.
    2. Record file_row = physical CSV line number for traceability.
    3. Strip embedded header rows (common simulator log artifact).
    4. Apply column name aliases for cross-circuit compatibility.
    5. Coerce numeric columns.
    6. Validate required columns and numeric integrity.
    7. Compute and print statistics.
    8. Print first-5 sample.

    Returns
    -------
    pd.DataFrame  Clean, annotated frame ready for Phase 2/3.
    """
    print("\n" + "─" * 60)
    print("  PHASE 1: DATA LOADING AND EXPLORATION")
    print("─" * 60)

    df = load_test_data(data_path)   # also sets file_row = physical CSV line

    # ── cleaning (header rows carry original names, so strip before aliasing) ─
    df = _strip_embedded_headers(df)

    # ── apply column aliases ──────────────────────────────────────────────────
    df = _apply_column_aliases(df)
    df = _coerce_numeric_columns(df)

    # ── validation ───────────────────────────────────────────────────────────
    if not validate_data(df, strict=False):
        raise ValueError("Validation failed. Check CSV format.")

    # ── reporting ─────────────────────────────────────────────────────────────
    stats = compute_statistics(df)
    print_statistics(stats)

    print("  Sample (first 5 rows):")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(df.head().to_string(index=False))

    print(f"\n✓ Phase 1 complete — {len(df)} clean rows ready.\n")
    return df


# ── Legacy alias ──────────────────────────────────────────────────────────────
def phase_1_data_loading(data_path: str | Path) -> pd.DataFrame:
    """Alias for load_and_prepare() — preserves backward compatibility."""
    return load_and_prepare(data_path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 1: Load and explore digital circuit regression CSV"
    )
    default = resolve_default_data_path()
    p.add_argument("--data-path", "-d", default=str(default),
                   help=f"Path to results CSV (default: {default})")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_and_prepare(args.data_path)


if __name__ == "__main__":
    main()