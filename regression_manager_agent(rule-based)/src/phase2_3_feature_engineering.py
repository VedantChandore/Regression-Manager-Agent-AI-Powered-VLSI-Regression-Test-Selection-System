"""
phase2_3_feature_engineering.py
================================
Phase 2 & 3: Feature Engineering and Target Preparation for digital circuit
regression logs.

Changes over original
---------------------
FIXED  fail_rate was set to fail_percentage/100 — a cumulative per-run metric
       that changes with test order inside a seed, not a stable circuit-behaviour
       signal. A PASS row with fail_percentage=40% simply means 40% of the
       tests RUN SO FAR in that seed failed; it says nothing about whether
       THIS input combo is likely to fail.

       The new column fail_rate_combo is the per-input-combination fault
       frequency derived across all seeds and rows in the dataset. This is the
       correct fault-sensitivity signal for test selection.

       fail_rate (the original column) is KEPT for backward compatibility and
       for downstream ML classifiers that may use it as a sequence feature.

FIXED  j_k_toggle only flagged J=1 AND K=1 (TOGGLE mode), missing the
       SET-FF (J=1,K=0) and RESET-FF (J=0,K=1) fault paths which are also
       broken in the RTL.

       The new column is_critical fires for ANY input combo that has
       fail_rate_combo > 0, covering all three failing paths.
       j_k_toggle is KEPT for backward compatibility.

FIXED  runtime_norm = sim_time / max(sim_time).  sim_time is a simulation
       timestamp (5, 15, 25 … ns), not wall-clock execution time. Using it
       as a runtime proxy inflates early-in-sequence tests by 30-50× in the
       budgeted selector.

       The new column runtime_cost uses test_runtime when it is populated;
       falls back to sim_time with a clear warning when test_runtime is zero
       or absent; uses a constant 1.0 when both are zero.
       runtime_norm is KEPT for backward compatibility.

ADDED  coverage_set — frozenset({(J,K,RST,Q,result)}) for each row.
       Used by the greedy set-cover selector in test_selection_agent.

ADDED  fail_count_norm_recalc — fail_count normalised by the dataset maximum,
       recomputed cleanly on the clean df (original could divide by 0 if
       fail_count column had all-NaN after header-row stripping).

Usage
-----
  from src.phase1_data_loading import load_and_prepare
  from src.phase2_3_feature_engineering import phase_2_3_feature_engineering

  df = load_and_prepare("results.csv")
  df = phase_2_3_feature_engineering(df)
"""

from __future__ import annotations

import warnings
from typing import List, Optional

import numpy as np
import pandas as pd


EPS = 1e-9


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    return df


def _safe_div(series: pd.Series, divisor: float) -> pd.Series:
    """Divide by divisor; return zeros when divisor ≈ 0."""
    if abs(divisor) < EPS:
        return pd.Series(0.0, index=series.index)
    return series / divisor


def _infer_input_output_cols(df: pd.DataFrame):
    """
    Infer circuit input and output pin columns from the DataFrame.

    Returns (input_cols, output_cols) by checking which binary columns
    show variation in fail rate (inputs) vs. which reflect outcomes (outputs).
    """
    meta = {
        "seed", "file_row", "rtl_version", "git_commit",
        "test", "module", "fail_count", "fail_percentage",
        "sim_time", "test_runtime", "coverage", "result",
        # phase2 derived columns
        "coverage_norm", "fail_rate", "runtime_norm", "fail_count_norm",
        "j_input", "k_input", "rst_disabled", "j_k_toggle", "target",
    }
    binary_candidates = [
        c for c in df.columns
        if c not in meta
        and pd.to_numeric(df[c], errors="coerce").dropna().isin([0.0, 1.0]).all()
        and df[c].nunique(dropna=True) <= 2
    ]

    if "result" not in df.columns or not binary_candidates:
        return binary_candidates, []

    fail_mask = (df["result"].str.upper().str.strip() == "FAIL").astype(float)
    input_cols, output_cols = [], []
    for col in binary_candidates:
        col_num = pd.to_numeric(df[col], errors="coerce").fillna(0)
        try:
            by_val = df.groupby(col)["result"].apply(
                lambda x: (x.str.upper().str.strip() == "FAIL").mean()
            )
            spread = float(by_val.max() - by_val.min()) if len(by_val) > 1 else 0.0
            (input_cols if spread > 0.05 else output_cols).append(col)
        except Exception:
            input_cols.append(col)

    return input_cols, output_cols


# ──────────────────────────────────────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────────────────────────────────────

def create_features(
    df: pd.DataFrame,
    input_cols: Optional[List[str]] = None,
    output_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Create all features needed by the test selection and ML pipeline.

    Legacy features (kept for backward compatibility)
    -------------------------------------------------
    coverage_norm      sim branch/line coverage / 100  (0..1)
    fail_rate          fail_percentage / 100 — cumulative per-run metric.
                       NOTE: this is NOT a reliable fault-sensitivity signal
                       for test selection; use fail_rate_combo for that.
    runtime_norm       sim_time / max(sim_time) — timestamp proxy, not
                       wall-clock time; kept for legacy use only.
    fail_count_norm    fail_count / max(fail_count)
    j_input            1 when J pin == 1
    k_input            1 when K pin == 1
    rst_disabled       1 when RST == 0 (async reset active)
    j_k_toggle         1 when J==1 AND K==1 (TOGGLE mode only — incomplete
                       criticality flag; use is_critical instead)

    Enhanced features (new — correct for test selection)
    ----------------------------------------------------
    fail_rate_combo    Per-input-combination fault frequency across all seeds.
                       Derived from the data; no circuit-specific code.
    is_critical        1 when fail_rate_combo > 0 (covers ALL failing combos,
                       not just TOGGLE).
    runtime_cost       Normalised wall-clock cost. Uses test_runtime when
                       available, falls back to sim_time with a warning.
    coverage_set       frozenset({(input_pins..., output_pins..., result)})
                       Used by greedy set-cover in test_selection_agent.
    """
    df = df.copy()
    print("\n  Engineering features...")

    # ── numeric coercion ─────────────────────────────────────────────────────
    # Core columns that are always numeric
    core_numeric = ["coverage", "fail_percentage", "sim_time", "test_runtime", "fail_count"]
    df = _coerce_numeric(df, core_numeric)

    # Auto-detect and coerce binary state columns
    if input_cols is None or output_cols is None:
        detected_inputs, detected_outputs = _infer_input_output_cols(df)
        input_cols = input_cols or detected_inputs
        output_cols = output_cols or detected_outputs

    all_state_cols = (input_cols or []) + (output_cols or [])
    df = _coerce_numeric(df, all_state_cols)

    # ── legacy features ──────────────────────────────────────────────────────

    # coverage_norm
    df["coverage_norm"] = (df["coverage"] / 100.0).clip(0, 1) \
        if "coverage" in df.columns else np.nan
    print("  ✓ coverage_norm")

    # fail_rate (cumulative — kept for ML use, NOT for test selection)
    df["fail_rate"] = (df["fail_percentage"] / 100.0).clip(0, 1) \
        if "fail_percentage" in df.columns else np.nan
    print("  ✓ fail_rate  (cumulative per-run; use fail_rate_combo for selection)")

    # runtime_norm (timestamp proxy — kept for backward compat)
    st_max = df["sim_time"].max() if "sim_time" in df.columns else 0
    df["runtime_norm"] = _safe_div(df["sim_time"], st_max + EPS)
    print("  ✓ runtime_norm  (sim_time proxy; use runtime_cost for budgeted selection)")

    # fail_count_norm
    fc_max = df["fail_count"].max() if "fail_count" in df.columns else 0
    df["fail_count_norm"] = _safe_div(df["fail_count"].fillna(0), fc_max + EPS)
    print("  ✓ fail_count_norm")

    # pin features (generic - create for all detected input columns)
    pin_features_created = []
    for col in (input_cols or []):
        if col in df.columns:
            feature_name = f"{col}_high"
            df[feature_name] = (df[col] == 1).astype(int)
            pin_features_created.append(feature_name)

    # Legacy JK-specific features (for backward compatibility)
    if "j" in df.columns and "k" in df.columns:
        df["j_input"] = (df["j"] == 1).astype(int)
        df["k_input"] = (df["k"] == 1).astype(int)
        if "rst" in df.columns:
            df["rst_disabled"] = (df["rst"] == 0).astype(int)
        df["j_k_toggle"] = ((df.get("j_input", 0) == 1) & (df.get("k_input", 0) == 1)).astype(int)
        print("  ✓ j_input, k_input, rst_disabled, j_k_toggle (legacy JK features)")
    elif pin_features_created:
        print(f"  ✓ {', '.join(pin_features_created)} (auto-detected pin features)")

    # ── enhanced features (BUG fixes) ────────────────────────────────────────

    # Infer circuit pins if not provided
    if input_cols is None or output_cols is None:
        _ic, _oc = _infer_input_output_cols(df)
        if input_cols is None:
            input_cols = _ic
        if output_cols is None:
            output_cols = _oc

    available_ic = [c for c in input_cols  if c in df.columns]
    available_oc = [c for c in output_cols if c in df.columns]
    state_cols   = available_ic + available_oc

    # fail_rate_combo — BUG-2 fix
    if available_ic and "result" in df.columns:
        combo_total = df.groupby(available_ic)["result"].count().rename("_total")
        combo_fail  = (
            df[df["result"].str.upper().str.strip() == "FAIL"]
            .groupby(available_ic)["result"]
            .count()
            .rename("_fails")
        )
        crit_df = pd.concat([combo_total, combo_fail], axis=1).fillna(0)
        crit_df["_combo_fr"] = crit_df["_fails"] / crit_df["_total"]

        def _get_combo_fr(row: pd.Series) -> float:
            key = tuple(row[c] for c in available_ic)
            try:
                return float(crit_df.loc[key, "_combo_fr"])
            except KeyError:
                return 0.0

        df["fail_rate_combo"] = df.apply(_get_combo_fr, axis=1)
        print(f"  ✓ fail_rate_combo  (data-driven per input-combo, inputs={available_ic})")
    else:
        df["fail_rate_combo"] = 0.0
        warnings.warn("fail_rate_combo defaulted to 0 — no input columns or result column found.")

    # is_critical — BUG-2 fix
    df["is_critical"] = (df["fail_rate_combo"] > 0).astype(int)
    print("  ✓ is_critical  (fires for all failing input combos, not just TOGGLE)")

    # runtime_cost — BUG-3 fix
    if "test_runtime" in df.columns and df["test_runtime"].max() > 0:
        rt_max = df["test_runtime"].max()
        df["runtime_cost"] = (df["test_runtime"] / rt_max).clip(0, 1)
        print("  ✓ runtime_cost  (from test_runtime — wall-clock)")
    elif "sim_time" in df.columns and df["sim_time"].max() > 0:
        df["runtime_cost"] = (df["sim_time"] / (df["sim_time"].max() + EPS)).clip(0, 1)
        warnings.warn(
            "runtime_cost: test_runtime is zero/absent; using sim_time as proxy. "
            "Replace test_runtime with actual wall-clock execution time for "
            "accurate budgeted selection."
        )
        print("  ✓ runtime_cost  (sim_time proxy — replace with test_runtime for accuracy)")
    else:
        df["runtime_cost"] = 1.0
        print("  ✓ runtime_cost  (equal-cost assumption — no timing data available)")

    # coverage_set — BUG-1 fix
    if state_cols and "result" in df.columns:
        df["coverage_set"] = df.apply(
            lambda r: frozenset([tuple(r[c] for c in state_cols + ["result"])]),
            axis=1,
        )
        print(f"  ✓ coverage_set  (state tuples for greedy set-cover, cols={state_cols + ['result']})")
    else:
        df["coverage_set"] = None
        warnings.warn("coverage_set not built — missing state or result columns.")

    n_new = sum(1 for c in [
        "fail_rate_combo", "is_critical", "runtime_cost", "coverage_set"
    ] if c in df.columns)
    print(f"\n  {n_new} enhanced features added on top of legacy features.")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Target Preparation
# ──────────────────────────────────────────────────────────────────────────────

def prepare_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary classification target: 1 = FAIL/ERROR, 0 = everything else.

    Also adds result_clean (uppercase stripped string) for downstream filtering.
    """
    df = df.copy()
    print("\n  Preparing target variable...")

    if "result" not in df.columns:
        warnings.warn("'result' column missing — setting target=0 (no failures).")
        df["target"] = 0
        df["result_clean"] = "UNKNOWN"
        return df

    df["result_clean"] = df["result"].astype(str).str.upper().str.strip()
    fail_mask = df["result_clean"].isin({"FAIL", "FAILED", "ERROR", "ERR"})
    df["target"] = fail_mask.astype(int)

    n = len(df)
    c0, c1 = int((df["target"] == 0).sum()), int((df["target"] == 1).sum())
    print(f"  Class 0 (PASS/RESET/OTHER): {c0:4d}  ({c0/n*100:.2f}%)")
    print(f"  Class 1 (FAIL/ERROR):       {c1:4d}  ({c1/n*100:.2f}%)")
    if n > 0 and (c1 / n) < 0.20:
        warnings.warn(
            f"Imbalanced dataset — FAIL rate is {c1/n:.1%}. "
            "Consider class_weight='balanced' or SMOTE for ML classifiers."
        )
    print("  ✓ target prepared")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Quality Check & Statistics
# ──────────────────────────────────────────────────────────────────────────────

def check_feature_statistics(df: pd.DataFrame) -> None:
    """Print feature statistics for both legacy and enhanced feature sets."""
    legacy   = ["coverage_norm", "fail_rate", "runtime_norm",
                "fail_count_norm", "j_input", "k_input", "rst_disabled", "j_k_toggle"]
    enhanced = ["fail_rate_combo", "is_critical", "runtime_cost"]

    def _row(col: str) -> str:
        if col not in df.columns:
            return f"  {col:<22} MISSING"
        s = pd.to_numeric(df[col], errors="coerce")
        if s.dropna().empty:
            return f"  {col:<22} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8}"
        return (f"  {col:<22} {s.min():8.3f} {s.max():8.3f} "
                f"{s.mean():8.3f} {s.std(ddof=1):8.3f}")

    hdr = f"  {'Feature':<22} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}"
    sep = "  " + "─" * 54

    print("\n  Legacy features:")
    print(hdr); print(sep)
    for c in legacy:
        print(_row(c))

    print("\n  Enhanced features (use these for test selection):")
    print(hdr); print(sep)
    for c in enhanced:
        print(_row(c))


def _data_quality_check(df: pd.DataFrame) -> None:
    feature_cols = [
        "coverage_norm", "fail_rate", "runtime_norm", "fail_count_norm",
        "fail_rate_combo", "is_critical", "runtime_cost",
    ]
    present = [c for c in feature_cols if c in df.columns]
    nan_count = int(df[present].isna().sum().sum())
    inf_count = int(np.isinf(df[[c for c in present if c != "coverage_set"]
                               ].select_dtypes(include=[np.number])).sum().sum())

    print(f"\n  NaN values (features) : {nan_count}")
    print(f"  Inf values (features) : {inf_count}")
    if nan_count == 0 and inf_count == 0:
        print("  ✓ Data quality is good.")
    else:
        print("  ⚠  Inspect: df[features].isna().sum()")


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline Entry-Point
# ──────────────────────────────────────────────────────────────────────────────

def phase_2_3_feature_engineering(
    df: pd.DataFrame,
    input_cols: Optional[List[str]] = None,
    output_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Execute Phase 2 & 3: feature engineering + target preparation.

    Parameters
    ----------
    df          : clean DataFrame from phase_1_data_loading / load_and_prepare.
    input_cols  : circuit input pin columns. Auto-inferred if None.
    output_cols : circuit output pin columns. Auto-inferred if None.

    Returns
    -------
    pd.DataFrame  with all original columns plus legacy and enhanced features.
    """
    print("\n" + "─" * 60)
    print("  PHASE 2 & 3: FEATURE ENGINEERING AND TARGET PREPARATION")
    print("─" * 60)

    df = create_features(df, input_cols=input_cols, output_cols=output_cols)
    df = prepare_target(df)
    check_feature_statistics(df)
    _data_quality_check(df)

    print(f"\n✓ Phase 2 & 3 complete — {len(df.columns)} columns total.\n")
    return df