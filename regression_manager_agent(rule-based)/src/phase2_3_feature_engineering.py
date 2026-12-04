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

FIXED  (Dec 2026) Label leakage. Pins used to be classified as inputs when
       their FAIL rate varied, so outputs (q, act_Q …) became "inputs" and
       fail_rate_combo/is_critical reproduced the row's own result. Column
       roles are now detected by NAME (detect_column_roles); outcomes
       (result, observed outputs) never enter the state or the criticality key.

FIXED  (Dec 2026) coverage_set used to include the observed outputs and the
       result, which are only known after a test runs. It now holds the
       stimulus-side bin: inputs + expected values + previous state. For
       sequential outputs (q, count …) a prev_<pin> column is derived per seed
       so flip-flop coverage is over transitions, not snapshots.

FIXED  (Dec 2026) Non-numeric columns (e.g. TestName) passed the "binary"
       check and became NaN inside state tuples; NaN != NaN made every row a
       unique state. Only numeric columns are used now and NaN is normalised.

FIXED  (Dec 2026) Multi-bit columns (A, B, Expected …) were ignored. Columns
       with <= MAX_STATE_LEVELS values are used as-is; wider ones are binned.

FIXED  (Dec 2026) runtime_cost no longer uses sim_time (a timestamp). It is
       each test's share of full-suite runtime: test_runtime when available,
       else equal cost.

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

import re
import warnings
from typing import Any, Dict, List, Optional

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



# ──────────────────────────────────────────────────────────────────────────────
# Column-role detection (stimulus vs. outcome)
# ──────────────────────────────────────────────────────────────────────────────
#
# Test selection happens BEFORE tests run on a new RTL version, so the
# coverage "state" a test exercises must be built only from what is known up
# front: the stimulus (inputs), the reference model's expected values, and the
# previous state of sequential elements. Observed DUT outputs and the PASS/FAIL
# result are OUTCOMES — using them as state (or as a criticality key) leaks
# the label into the selector.

MAX_STATE_LEVELS = 32   # numeric columns with more distinct values are binned

_META_NAMES = {
    "module", "test", "testname", "test_name", "seed", "test_id", "testid",
    "rtl_version", "git_commit", "commit", "fail_count", "fail_percentage",
    "sim_time", "test_runtime", "runtime", "coverage", "coverage_percent",
    "deltacov", "delta_cov", "file_row", "result", "pass_fail", "passfail",
    "status", "cycle", "index", "id", "run_time_ns", "time",
}
_DERIVED_NAMES = {
    "coverage_norm", "fail_rate", "runtime_norm", "fail_count_norm",
    "j_input", "k_input", "rst_disabled", "j_k_toggle", "target",
    "result_clean", "fail_rate_combo", "is_critical", "runtime_cost",
    "coverage_set", "state_key", "priority_score", "priority_score_norm",
    "priority_score_final",
}
# Bare output-pin names (no exp_/act_ prefix) — treated as observed outputs.
_OUTPUT_PIN_NAMES = {
    "q", "qn", "q_bar", "qbar", "out", "dout", "y", "z", "sum", "carry",
    "cout", "diff", "borrow", "count", "state", "next_state", "gt", "eq", "lt",
}
# Output pins whose previous value is part of a sequential circuit's state.
_SEQUENTIAL_OUTPUT_NAMES = {"q", "qn", "q_bar", "qbar", "count", "state"}

_RE_PREV = re.compile(r"^(?i:prev(?:ious)?)(?:_|[A-Z0-9]|$)")
_RE_EXP = re.compile(r"^(?i:exp(?:ected)?)(?:_|[A-Z0-9]|$)")
_RE_ACT = re.compile(r"^(?i:act(?:ual)?)(?:_|[A-Z0-9]|$)")


def _is_numeric_col(s: pd.Series) -> bool:
    present = s.notna().sum()
    if present == 0:
        return False
    return pd.to_numeric(s, errors="coerce").notna().sum() >= 0.9 * present


def detect_column_roles(
    df: pd.DataFrame,
    input_cols: Optional[List[str]] = None,
    output_cols: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    """
    Classify columns by NAME into circuit roles (never by fail rate):

      inputs      stimulus pins (j, k, rst, A, B, T, Input_Enable …)
      expected    reference-model values (exp_*, Expected*) — known pre-run
      prev_state  previous-state columns (prev_*)
      outputs     bare observed output pins (q, sum, carry …) — outcome
      observed    actual DUT values (act_*, Actual*) — outcome

    Explicit input_cols / output_cols override the inferred inputs/outputs.
    """
    roles: Dict[str, List[str]] = {
        "inputs": [], "expected": [], "prev_state": [], "outputs": [], "observed": [],
    }
    for col in df.columns:
        name = str(col).strip()
        low = name.lower()
        if (low in _META_NAMES or low in _DERIVED_NAMES or low.endswith("_high")
                or "time" in low or "cov" in low):
            continue
        if not _is_numeric_col(df[col]):
            continue
        if _RE_PREV.match(name):
            roles["prev_state"].append(col)
        elif _RE_EXP.match(name):
            roles["expected"].append(col)
        elif _RE_ACT.match(name):
            roles["observed"].append(col)
        elif low in _OUTPUT_PIN_NAMES:
            roles["outputs"].append(col)
        else:
            roles["inputs"].append(col)

    if output_cols is not None:
        roles["outputs"] = [c for c in output_cols if c in df.columns]
        for key in ("inputs", "expected", "prev_state", "observed"):
            roles[key] = [c for c in roles[key] if c not in roles["outputs"]]
    if input_cols is not None:
        roles["inputs"] = [c for c in input_cols if c in df.columns]
        for key in ("expected", "prev_state", "outputs", "observed"):
            roles[key] = [c for c in roles[key] if c not in roles["inputs"]]
    return roles


def _derive_prev_state(df: pd.DataFrame, roles: Dict[str, List[str]]) -> pd.DataFrame:
    """
    For sequential output pins (q, count, state …) without an existing prev_*
    column, add prev_<pin> = the pin's value on the previous row of the same
    seed (file order). The first row of each sequence gets -1 (unknown).
    """
    existing = {str(c).lower() for c in roles["prev_state"]}
    for col in roles["outputs"]:
        low = str(col).lower()
        if low not in _SEQUENTIAL_OUTPUT_NAMES:
            continue
        new_col = f"prev_{col}"
        if new_col.lower() in existing or new_col in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if "seed" in df.columns:
            prev = vals.groupby(df["seed"]).shift(1)
        else:
            prev = vals.shift(1)
        df[new_col] = prev.fillna(-1)
        roles["prev_state"].append(new_col)
    return df


def _bin_high_cardinality(s: pd.Series, n_bins: int = 8) -> pd.Series:
    """
    Bin a wide numeric column into boundary + quantile bins
    (0 = minimum value, n+1 = maximum value, 1..n = quantile bins).
    """
    num = pd.to_numeric(s, errors="coerce")
    codes = pd.qcut(num, q=n_bins, labels=False, duplicates="drop") + 1
    codes = codes.where(num != num.min(), 0)
    codes = codes.where(num != num.max(), n_bins + 1)
    return codes


def _state_value(v: Any) -> Any:
    """Normalise a state cell so equal values hash/compare equal (no NaN)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return int(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    return v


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

    Enhanced features (correct for test selection)
    ----------------------------------------------
    state_key          Readable key of the coverage bin a test exercises,
                       built ONLY from stimulus-side columns: inputs,
                       expected (reference-model) values and previous state.
                       Never includes observed outputs or the result.
    coverage_set       frozenset({state tuple}) — same bin, used by greedy.
    fail_rate_combo    Historical FAIL frequency of the test's coverage bin
                       across all seeds (a stimulus-keyed prior, no label
                       leakage from the row's own outcome columns).
    is_critical        1 when fail_rate_combo > 0.
    runtime_cost       Each test's share of total full-suite runtime (sums to
                       1.0). Uses test_runtime when populated; otherwise every
                       test costs the same (sim_time is a timestamp, not cost).

    Column roles and state columns are stored in df.attrs["column_roles"] and
    df.attrs["state_cols"].
    """
    df = df.copy()
    print("\n  Engineering features...")

    # ── numeric coercion ─────────────────────────────────────────────────────
    core_numeric = ["coverage", "fail_percentage", "sim_time", "test_runtime", "fail_count"]
    df = _coerce_numeric(df, core_numeric)

    # ── column roles (by name — never by fail rate) ──────────────────────────
    roles = detect_column_roles(df, input_cols=input_cols, output_cols=output_cols)
    pin_cols = [c for k in roles for c in roles[k]]
    df = _coerce_numeric(df, pin_cols)
    df = _derive_prev_state(df, roles)
    input_cols = roles["inputs"]
    print(
        f"  ✓ column roles  inputs={roles['inputs']} expected={roles['expected']} "
        f"prev_state={roles['prev_state']} outcome={roles['outputs'] + roles['observed']}"
    )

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
    print("  ✓ runtime_norm  (sim_time proxy; legacy only)")

    # fail_count_norm (0 when the dataset has no fail_count column).
    # fail_count is cumulative INCLUDING the current row, so subtract the
    # row's own failure — otherwise the feature leaks this row's result.
    prior_fails = df["fail_count"].fillna(0)
    if "result" in df.columns:
        own_fail = (df["result"].astype(str).str.upper().str.strip() == "FAIL").astype(float)
        prior_fails = (prior_fails - own_fail).clip(lower=0)
    fc_max = prior_fails.max()
    fc_max = 0.0 if pd.isna(fc_max) else float(fc_max)
    df["fail_count_norm"] = _safe_div(prior_fails, fc_max + EPS)
    print("  ✓ fail_count_norm")

    # pin features (binary inputs only)
    pin_features_created = []
    for col in input_cols:
        if df[col].dropna().isin([0, 1]).all():
            feature_name = f"{col}_high"
            df[feature_name] = (df[col] == 1).astype(int)
            pin_features_created.append(feature_name)

    # Legacy JK-specific features (for backward compatibility)
    if "j" in df.columns and "k" in df.columns:
        df["j_input"] = (df["j"] == 1).astype(int)
        df["k_input"] = (df["k"] == 1).astype(int)
        if "rst" in df.columns:
            df["rst_disabled"] = (df["rst"] == 0).astype(int)
        df["j_k_toggle"] = ((df["j_input"] == 1) & (df["k_input"] == 1)).astype(int)
        print("  ✓ j_input, k_input, rst_disabled, j_k_toggle (legacy JK features)")
    elif pin_features_created:
        print(f"  ✓ {', '.join(pin_features_created)} (auto-detected pin features)")

    # ── coverage bins (stimulus-side state) ──────────────────────────────────
    state_cols = roles["inputs"] + roles["expected"] + roles["prev_state"]
    binned = []
    state_frame = pd.DataFrame(index=df.index)
    for col in state_cols:
        if df[col].nunique(dropna=True) > MAX_STATE_LEVELS:
            state_frame[col] = _bin_high_cardinality(df[col])
            binned.append(col)
        else:
            state_frame[col] = df[col]

    if state_cols:
        tuples = [
            tuple(_state_value(v) for v in row)
            for row in state_frame[state_cols].itertuples(index=False, name=None)
        ]
        df["coverage_set"] = [frozenset([t]) for t in tuples]
        df["state_key"] = [
            "|".join(f"{c}={v}" for c, v in zip(state_cols, t)) for t in tuples
        ]
        n_bins = len(set(tuples))
        note = f", binned={binned}" if binned else ""
        print(f"  ✓ coverage_set  ({n_bins} bins over cols={state_cols}{note})")
    else:
        df["coverage_set"] = None
        df["state_key"] = None
        warnings.warn(
            "coverage_set not built — no stimulus columns detected. "
            "Pass input_cols=[...] explicitly for this dataset."
        )
        print("  ⚠  coverage_set NOT built — no stimulus columns detected")

    # ── fail_rate_combo / is_critical (keyed on the stimulus bin) ────────────
    if state_cols and "result" in df.columns:
        is_fail = (df["result"].astype(str).str.upper().str.strip() == "FAIL").astype(float)
        df["fail_rate_combo"] = is_fail.groupby(df["state_key"]).transform("mean")
        print("  ✓ fail_rate_combo  (historical FAIL rate per stimulus bin)")
    else:
        df["fail_rate_combo"] = 0.0
        warnings.warn("fail_rate_combo defaulted to 0 — no stimulus or result column found.")
    df["is_critical"] = (df["fail_rate_combo"] > 0).astype(int)
    print("  ✓ is_critical  (stimulus bins with any historical FAIL)")

    # ── runtime_cost: share of full-suite runtime ────────────────────────────
    if "test_runtime" in df.columns and df["test_runtime"].fillna(0).max() > 0:
        rt = df["test_runtime"].fillna(0).clip(lower=0)
        df["runtime_cost"] = rt / rt.sum()
        print("  ✓ runtime_cost  (from test_runtime — share of full-suite wall-clock)")
    else:
        df["runtime_cost"] = 1.0 / max(len(df), 1)
        warnings.warn(
            "runtime_cost: test_runtime is zero/absent; assuming equal cost per test. "
            "Populate test_runtime with wall-clock time for real budgeting."
        )
        print("  ✓ runtime_cost  (equal-cost assumption — no wall-clock data)")

    df.attrs["column_roles"] = roles
    df.attrs["state_cols"] = state_cols

    n_new = sum(1 for c in [
        "fail_rate_combo", "is_critical", "runtime_cost", "coverage_set", "state_key"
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
    # Legacy-only columns (fail_rate, runtime_norm) are NaN by design on
    # datasets without those source columns, so they are not checked here.
    feature_cols = [
        "coverage_norm", "fail_count_norm",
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