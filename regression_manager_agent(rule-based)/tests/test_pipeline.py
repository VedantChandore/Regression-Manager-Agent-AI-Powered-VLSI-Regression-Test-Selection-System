"""
Regression tests for the selection pipeline, one per bug fixed in Dec 2026
(see ANALYSIS.md §6). Run from the agent folder:

    ../.venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import contextlib
import csv
import io
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
DATA = Path(__file__).resolve().parents[2] / "data"
sys.path.insert(0, str(SRC))

from phase1_data_loading import load_and_prepare  # noqa: E402
from phase2_3_feature_engineering import (  # noqa: E402
    detect_column_roles,
    phase_2_3_feature_engineering,
)
from phase5_6_test_selection_agent import (  # noqa: E402
    _build_state_universe,
    budgeted_selection,
    compute_priority_score,
    evaluate_candidate_objective,
    greedy_coverage_selection,
    summarize_selection,
)

DATASETS = sorted(p.name for p in DATA.glob("*.csv"))
VALID_RESULTS = {"PASS", "FAIL", "RESET"}


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


_cache: dict = {}


def pipeline(name: str) -> pd.DataFrame:
    if name not in _cache:
        df = _quiet(load_and_prepare, DATA / name)
        df = _quiet(phase_2_3_feature_engineering, df)
        _cache[name] = _quiet(compute_priority_score, df)
    return _cache[name]


@pytest.mark.parametrize("name", DATASETS)
def test_embedded_headers_stripped(name):
    """C5: every embedded header row is removed, whatever the result column is called."""
    df = pipeline(name)
    assert set(df["result"].astype(str).str.upper().unique()) <= VALID_RESULTS


@pytest.mark.parametrize("name", DATASETS)
def test_file_row_is_physical_csv_line(name):
    """C6: file_row points at the exact CSV line of the test."""
    df = pipeline(name)
    lines = list(csv.reader((DATA / name).read_text().splitlines()))
    header = lines[0]
    kept = [c for c in header if c in df.columns]   # columns not renamed by aliasing
    assert kept

    def same(a, b):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return str(a).strip() == str(b).strip()

    for _, row in df.sample(min(25, len(df)), random_state=0).iterrows():
        raw = dict(zip(header, lines[int(row["file_row"]) - 1]))
        for col in kept:
            assert same(raw[col], row[col]), (row["file_row"], col, raw[col], row[col])


@pytest.mark.parametrize("name", DATASETS)
def test_state_never_contains_outcomes(name):
    """C1/C2: the coverage state is stimulus-only — no result, no observed outputs."""
    df = pipeline(name)
    roles = detect_column_roles(df)
    state_cols = df.attrs.get("state_cols", [])
    outcome_cols = set(roles["outputs"]) | set(roles["observed"]) | {"result"}
    assert state_cols, "no stimulus columns detected"
    assert not outcome_cols & set(state_cols)
    for states in df["coverage_set"]:
        (state,) = tuple(states)
        assert "PASS" not in state and "FAIL" not in state and "RESET" not in state


def test_jk_roles_and_transition_state():
    """C1/C8: q is an output, and JK coverage is over (j, k, rst, prev_q) transitions."""
    df = pipeline("jk_flipflop.csv")
    assert df.attrs["state_cols"] == ["j", "k", "rst", "prev_q"]
    assert "q" in df.attrs["column_roles"]["outputs"]


def test_tff_actual_output_not_an_input():
    df = pipeline("t_ff_dataset.csv")
    roles = df.attrs["column_roles"]
    assert "act_Q" in roles["observed"]
    assert "act_Q" not in df.attrs["state_cols"]


@pytest.mark.parametrize("name", DATASETS)
def test_universe_has_no_nan_and_dedupes(name):
    """C3: NaN never enters a state tuple, so identical stimuli collapse to one bin."""
    df = pipeline(name)
    universe = _build_state_universe(df)
    assert 0 < len(universe) < len(df)
    for state in universe:
        for v in state:
            assert not (isinstance(v, float) and v != v)


@pytest.mark.parametrize("name", DATASETS)
def test_greedy_full_coverage_one_per_bin(name):
    df = pipeline(name)
    sel = _quiet(greedy_coverage_selection, df)
    s = _quiet(summarize_selection, sel, df)
    assert s["state_coverage_pct"] == 100.0
    assert s["n_selected"] == s["n_universe"]
    assert sel["file_row"].is_unique


def test_empty_universe_is_an_error_not_success():
    """C4: no stimulus columns → greedy refuses, objective marks it infeasible."""
    df = pd.DataFrame({
        "result": ["PASS", "FAIL", "PASS"],
        "coverage": [50.0, 60.0, 70.0],
        "sim_time": [5, 15, 25],
        "file_row": [2, 3, 4],
    })
    df = _quiet(phase_2_3_feature_engineering, df)
    df = _quiet(compute_priority_score, df)
    with pytest.raises(ValueError, match="universe is empty"):
        greedy_coverage_selection(df)
    ev = _quiet(evaluate_candidate_objective, df.head(1), df, c_min=1.0)
    assert ev["feasible"] is False
    assert ev["metrics"]["coverage_ratio"] == 0.0


@pytest.mark.parametrize("name", DATASETS)
def test_runtime_cost_is_share_of_suite(name):
    """C10: runtime_cost sums to 1 and is not derived from the sim_time timestamp."""
    df = pipeline(name)
    assert df["runtime_cost"].sum() == pytest.approx(1.0)
    sel = _quiet(budgeted_selection, df, time_budget=0.2)
    assert sel["runtime_cost"].sum() <= 0.2 + 1e-9


def test_critical_combos_generic():
    """C11: critical-combo metric works for non-JK circuits."""
    df = pipeline("t_ff_dataset.csv")
    s = _quiet(summarize_selection, _quiet(greedy_coverage_selection, df), df)
    assert s["critical_combos_total"] > 0
    assert s["critical_combos_hit"] == s["critical_combos_total"]


# ── agent / tool layer ──────────────────────────────────────────────────────

def test_dataset_routing_whole_words():
    """A1/A3: substring aliases no longer hijack routing."""
    from agent import _infer_dataset_from_text as route
    assert route("What does that look like?") is None
    assert route("I encountered an issue") is None
    assert route("What does the subtractor dataset look like?") == "data/4bit_subtractor_data.csv"
    assert route("analyze the comparator") == "data/reg_comparator_data.csv"
    assert route("Give me optimal tests for JK flip-flop") == "data/jk_flipflop.csv"
    assert route("optimal tests for down counter") == "data/reg_downcounter.csv"
    assert route("run the half adder") == "data/half_adder_dataset.csv"


def test_selection_summary_auto_uses_latest():
    """A2: get_selection_summary() with the default dut_name finds the last selection."""
    import tools
    res = _quiet(tools.run_greedy_coverage_selection, str(DATA / "t_ff_dataset.csv"))
    assert res["success"]
    summary = tools.get_selection_summary()
    assert summary["success"], summary
    assert summary["dut_name"] == "t_ff"


def test_execute_tool_tolerates_bad_arguments():
    """A4: unknown or missing LLM arguments return an error dict instead of raising."""
    import tools
    res = _quiet(tools.execute_tool, "get_dataset_info",
                 {"csv_path": str(DATA / "jk_flipflop.csv"), "bogus": 1})
    assert res["success"] and res["ignored_arguments"] == ["bogus"]
    res = tools.execute_tool("run_top_k_selection", {})
    assert res["success"] is False and "csv_path" in res["error"]
